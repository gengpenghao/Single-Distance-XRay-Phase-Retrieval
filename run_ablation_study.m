% =========================================================================
% Ablation Study: Single-Distance Physics-Constrained Phase Retrieval
% =========================================================================
% Reproduces the component ablation benchmark (Supplementary Material,
% Sec. S6, Table S1, and Figs. S6-S7) under an inverse-crime-free
% discretization protocol (2x oversampled forward Fresnel propagation
% followed by 2x2 detector pixel binning and Poisson shot noise).
%
% Evaluated configurations:
%   1. TIE (Paganin)           : Deterministic single-material analytical baseline
%   2. Var A (Pure Wirtinger)  : TIE + unconstrained Wirtinger gradient descent
%   3. Var B (+Sobolev)        : Var A + Fourier-domain Sobolev preconditioning
%   4. Var C (+Charbonnier TV) : Var B + edge-preserving Charbonnier TV
%   5. Full (Proposed)         : Var C + non-positivity & L1 background damping
%
% Requirements: MATLAB R2020b or later (tested on R2022b), Image Processing
% Toolbox, Statistics and Machine Learning Toolbox. Optional: Parallel
% Computing Toolbox with a CUDA-enabled GPU (automatically falls back to CPU).
% =========================================================================

clear; clc; close all;
rng(42); % Fix random seed for reproducibility

%% 1. Physical Parameters and Output Directory
lambda     = 1e-10;   % X-ray wavelength (1 Angstrom = 0.1 nm)
z          = 0.1;     % Sample-to-detector propagation distance (m)
dx         = 1e-6;    % Detector pixel size (1 um)
mu_val     = 0.02;    % Effective absorption-to-phase ratio (beta / delta)
N          = 512;     % Reconstruction grid height (pixels)
M          = 512;     % Reconstruction grid width (pixels)
N0_photons = 1e5;     % Incident photon flux (photons/pixel)

save_dir = fullfile('.', 'results', 'ablation_study');
if ~exist(save_dir, 'dir'), mkdir(save_dir); end

% Automatic GPU/CPU detection
[use_gpu, toDevice, toHost] = init_compute_device();

%% 2. Inverse-Crime-Free Forward Hologram Generation (2x Oversampling + 2x2 Binning)
fprintf('Generating synthetic hologram on 2x oversampled grid (%dx%d)...\n', 2*N, 2*M);
oversample = 2;
N_fine     = N * oversample;
M_fine     = M * oversample;
dx_fine    = dx / oversample;

% Ground-truth phase map on the fine grid ([-2, 0] rad)
phi_true_fine = -2 * phantom('Modified Shepp-Logan', N_fine);
% Downsampled ground truth on the 512x512 reconstruction grid (2x2 average)
phi_true_cpu  = squeeze(mean(mean(reshape(phi_true_fine, oversample, N, oversample, M), 1), 3));

% Zero-padded paraxial Fresnel propagation on the fine grid
pad_Nf  = round(N_fine / 2);
pad_Mf  = round(M_fine / 2);
N_pad_f = N_fine + 2 * pad_Nf;
M_pad_f = M_fine + 2 * pad_Mf;
core_Nf = pad_Nf+1 : pad_Nf+N_fine;
core_Mf = pad_Mf+1 : pad_Mf+M_fine;

phi_true_pad_f = padarray(toDevice(phi_true_fine), [pad_Nf, pad_Mf], 0, 'both');
dfx_f = 1 / (M_pad_f * dx_fine);
dfy_f = 1 / (N_pad_f * dx_fine);
[fx_f, fy_f] = meshgrid(toDevice((-M_pad_f/2 : M_pad_f/2-1) * dfx_f), ...
                        toDevice((-N_pad_f/2 : N_pad_f/2-1) * dfy_f));
H_fwd_f = exp(-1i * pi * lambda * z * (fx_f.^2 + fy_f.^2));

u_true_f    = exp(mu_val * phi_true_pad_f + 1i * phi_true_pad_f);
I_fine_pad  = abs(ifft2(ifftshift(H_fwd_f .* fftshift(fft2(u_true_f))))).^2;
I_fine_core = toHost(I_fine_pad(core_Nf, core_Mf));

% Detector pixel binning (2x2 average) onto the 512x512 grid
I_meas_clean_cpu = squeeze(mean(mean(reshape(I_fine_core, oversample, N, oversample, M), 1), 3));

% Signal-dependent Poisson shot noise
measured_photons = poissrnd(I_meas_clean_cpu * N0_photons);
I_meas_cpu       = max(measured_photons / N0_photons, 0);

%% 3. Coarse-Grid Inversion Operators and TIE (Paganin) Initialization
pad_N  = round(N / 2);
pad_M  = round(M / 2);
N_pad  = N + 2 * pad_N;
M_pad  = M + 2 * pad_M;
core_N = pad_N+1 : pad_N+N;
core_M = pad_M+1 : pad_M+M;

I_meas     = toDevice(I_meas_cpu);
I_meas_pad = padarray(I_meas, [pad_N, pad_M], 'symmetric', 'both');

dfx = 1 / (M_pad * dx);
dfy = 1 / (N_pad * dx);
[fx, fy] = meshgrid(toDevice((-M_pad/2 : M_pad/2-1) * dfx), ...
                    toDevice((-N_pad/2 : N_pad/2-1) * dfy));
f2    = fx.^2 + fy.^2;
H_fwd = exp(-1i * pi * lambda * z * f2);
H_inv = conj(H_fwd);

ops.Prop_Fwd = @(U) ifft2(ifftshift(H_fwd .* fftshift(fft2(U))));
ops.Prop_Inv = @(U) ifft2(ifftshift(H_inv .* fftshift(fft2(U))));
ops.toHost   = toHost;

% TIE (Paganin) baseline
t_tie = tic;
k2_tie         = (2 * pi * fx).^2 + (2 * pi * fy).^2;
filter_paganin = 1 ./ (1 + (lambda * z / (4 * pi * mu_val)) * k2_tie);
I_filtered     = real(ifft2(ifftshift(fftshift(fft2(I_meas_pad)) .* filter_paganin)));
phi_tie_pad    = min((1 / (2 * mu_val)) * log(max(I_filtered, 1e-6)), 0);
phi_tie_cpu    = toHost(phi_tie_pad(core_N, core_M));
time_tie       = toc(t_tie);

% Sobolev frequency-domain preconditioner and background support mask
f_nyquist           = 1 / (2 * dx);
sigma_freq          = 0.3 * f_nyquist;
ops.filter_grad     = exp(-f2 / (2 * sigma_freq^2));
ops.background_mask = phi_tie_pad > -0.02;
ops.core_N          = core_N;
ops.core_M          = core_M;

%% 4. Execute Four Progressive Ablation Variants
params.mu_val           = mu_val;
params.max_iter         = 150;
params.lr               = 0.05;
params.tv_weight        = 0.001;
params.charbonnier_beta = 0.01;
params.l1_shrinkage     = 0.001;

configs = {
    struct('name', 'Var A: Pure Wirtinger',    'sobolev', false, 'tv', false, 'phys', false);
    struct('name', 'Var B: + Sobolev',         'sobolev', true,  'tv', false, 'phys', false);
    struct('name', 'Var C: + Charbonnier TV',  'sobolev', true,  'tv', true,  'phys', false);
    struct('name', 'Full: + Phys Constraints', 'sobolev', true,  'tv', true,  'phys', true);
};

num_vars     = length(configs);
results_phi  = cell(1, num_vars);
results_loss = zeros(params.max_iter, num_vars);
results_time = zeros(1, num_vars);

for k = 1:num_vars
    cfg = configs{k};
    fprintf('>>> Running [%s]...\n', cfg.name);
    [phi_out, data_loss_hist, elapsed] = run_ablation_variant( ...
        I_meas, I_meas_pad, phi_tie_pad, ops, params, cfg);
    results_phi{k}     = phi_out;
    results_loss(:, k) = data_loss_hist;
    results_time(k)    = elapsed;
end

%% 5. Quantitative Metrics Evaluation and Export
method_names = {'TIE (Paganin)', 'Var A (Pure Wirtinger)', 'Var B (+Sobolev)', ...
                'Var C (+Charbonnier TV)', 'Full (Proposed)'};
all_phis     = [{phi_tie_cpu}, results_phi];
all_times    = [time_tie, results_time];

data_range  = max(phi_true_cpu(:)) - min(phi_true_cpu(:));
peak_val_sq = data_range^2;

mse_list  = zeros(1, 5);
psnr_list = zeros(1, 5);
ssim_list = zeros(1, 5);

fprintf('\n================================================================================\n');
fprintf('                  Ablation Study Quantitative Comparison (NF = %.3f)            \n', dx^2/(lambda*z));
fprintf('================================================================================\n');
fprintf('%-26s | %-12s | %-10s | %-8s | %-10s\n', 'Configuration', 'MSE', 'PSNR (dB)', 'SSIM', 'Time (s)');
fprintf('---------------------------|--------------|------------|----------|------------\n');

for i = 1:5
    p            = double(all_phis{i});
    mse_list(i)  = mean((p(:) - phi_true_cpu(:)).^2);
    psnr_list(i) = 10 * log10(peak_val_sq / mse_list(i));
    ssim_list(i) = ssim(p, phi_true_cpu, 'DynamicRange', data_range);
    fprintf('%-26s | %-12.4e | %-10.2f | %-8.4f | %-10.3f\n', ...
            method_names{i}, mse_list(i), psnr_list(i), ssim_list(i), all_times(i));
end
fprintf('================================================================================\n');

T = table(method_names', mse_list', psnr_list', ssim_list', all_times', ...
    'VariableNames', {'Method', 'MSE', 'PSNR_dB', 'SSIM', 'Time_s'});
writetable(T, fullfile(save_dir, 'Ablation_Metrics.csv'));

%% 6. Visualization and High-Resolution Figure Export (300 DPI)
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
disp_range = [-2, 0];

% Figure 1: 2D Phase Comparison
fig_2d    = figure('Position', [50, 100, 1500, 750], 'Color', 'w', 'Name', 'Ablation 2D Comparison');
titles_2d = {'(a) Ground Truth', '(b) TIE (Paganin)', '(c) Var A: Pure Wirtinger', ...
             '(d) Var B: +Sobolev', '(e) Var C: +Charbonnier TV', '(f) Full (Proposed)'};
imgs_2d   = [{phi_true_cpu}, all_phis];

for i = 1:6
    subplot(2, 3, i);
    imagesc(imgs_2d{i});
    colormap(gca, flipud(gray)); % 0 rad -> black, -2 rad -> white
    axis image off;
    clim(disp_range);
    title(titles_2d{i}, 'FontSize', 13, 'FontWeight', 'bold');
    cb = colorbar; cb.Label.String = 'Phase (rad)'; cb.FontSize = 10;
end
exportgraphics(fig_2d, fullfile(save_dir, 'Ablation_2D_Comparison.png'), 'Resolution', 300);

% Figure 2: Data Fidelity Loss Trajectories (Supplementary Fig. S7)
fig_conv = figure('Position', [150, 150, 800, 520], 'Color', 'w', 'Name', 'Ablation Convergence');
colors   = {'#D95319', '#EDB120', '#0072BD', '#A2142F'};
styles   = {':', '--', '-.', '-'};
hold on;
for k = 1:num_vars
    semilogy(1:params.max_iter, results_loss(:, k), 'LineStyle', styles{k}, ...
             'Color', colors{k}, 'LineWidth', 2.0, 'DisplayName', configs{k}.name);
end
grid on; box on;
set(gca, 'FontSize', 13, 'LineWidth', 1.2, 'YScale', 'log');
xlabel('Iteration', 'FontSize', 15);
ylabel('Data Fidelity Loss (log scale)', 'FontSize', 15);
title('Convergence Comparison Across Ablation Variants', 'FontSize', 15);
legend('Location', 'northeast', 'FontSize', 12);
exportgraphics(fig_conv, fullfile(save_dir, 'Ablation_Convergence.png'), 'Resolution', 300);

% Figure 3: Zoomed 1D Phase Profile Comparison (Supplementary Fig. S6)
line_idx = round(N * 0.62);
x_axis   = 1:M;
fig_1d   = figure('Position', [200, 200, 850, 500], 'Color', 'w', 'Name', 'Ablation 1D Profile');
plot(x_axis, phi_true_cpu(line_idx, :),   'k-',  'LineWidth', 2.2, 'DisplayName', 'Ground Truth'); hold on;
plot(x_axis, phi_tie_cpu(line_idx, :),    'b--', 'LineWidth', 1.6, 'DisplayName', 'TIE (Paganin)');
plot(x_axis, results_phi{1}(line_idx, :), ':',   'Color', [0.85 0.33 0.10], 'LineWidth', 1.5, 'DisplayName', 'Var A: Pure Wirtinger');
plot(x_axis, results_phi{2}(line_idx, :), '-.',  'Color', [0.93 0.69 0.13], 'LineWidth', 1.5, 'DisplayName', 'Var B: +Sobolev');
plot(x_axis, results_phi{4}(line_idx, :), 'r-',  'LineWidth', 1.8, 'DisplayName', 'Full (Proposed)');
xlim([395, 455]); ylim([-0.55, 0.15]);
grid on; box on;
set(gca, 'FontSize', 13, 'LineWidth', 1.2);
xlabel('Pixel Index (x)', 'FontSize', 15);
ylabel('Phase Shift (rad)', 'FontSize', 15);
title('Zoomed 1D Phase Profile (Pixels 395-455)', 'FontSize', 15);
legend('Location', 'southwest', 'FontSize', 11);
exportgraphics(fig_1d, fullfile(save_dir, 'Ablation_1D_Profile.png'), 'Resolution', 300);

fprintf('\nAblation study complete. Results saved to: %s\n', save_dir);

%% ========================================================================
%  Local Helper Functions
% =========================================================================
function [phi_est, data_loss_hist, elapsed_time] = run_ablation_variant( ...
    I_meas, I_meas_pad, phi_tie_pad, ops, p, cfg)

    iter_timer     = tic;
    phi_y          = phi_tie_pad;
    phi_prev       = phi_tie_pad;
    t              = 1;
    lr             = p.lr;
    data_loss_hist = zeros(p.max_iter, 1);

    % Initial objective energy evaluation
    u_init         = exp(p.mu_val * phi_tie_pad + 1i * phi_tie_pad);
    I_init         = abs(ops.Prop_Fwd(u_init)).^2;
    res_init       = I_init(ops.core_N, ops.core_M) - I_meas;
    data_loss_prev = 0.5 * sum(res_init(:).^2);

    if cfg.tv
        tv_loss_prev = calc_charbonnier_tv(phi_tie_pad, p.charbonnier_beta);
        loss_prev    = data_loss_prev + p.tv_weight * tv_loss_prev;
    else
        loss_prev    = data_loss_prev;
    end

    for iter = 1:p.max_iter
        % 1. Wirtinger data-fidelity gradient
        u_pad    = exp(p.mu_val * phi_y + 1i * phi_y);
        psi_z    = ops.Prop_Fwd(u_pad);
        res_pad  = abs(psi_z).^2 - I_meas_pad;
        g_pad    = ops.Prop_Inv(res_pad .* psi_z);
        grad_raw = 2 * (p.mu_val * real(g_pad .* conj(u_pad)) + imag(g_pad .* conj(u_pad)));

        % Module 1: Sobolev frequency-domain preconditioning
        if cfg.sobolev
            grad_data = real(ifft2(ifftshift(fftshift(fft2(grad_raw)) .* ops.filter_grad)));
        else
            grad_data = grad_raw;
        end
        phi_temp = phi_y - lr * grad_data;

        % Module 2: Edge-preserving Charbonnier TV update (coupled step size)
        if cfg.tv
            phix     = circshift(phi_temp, [0, -1]) - phi_temp;
            phiy     = circshift(phi_temp, [-1, 0]) - phi_temp;
            grad_mag = sqrt(phix.^2 + phiy.^2 + p.charbonnier_beta^2);
            div_x    = (phix ./ grad_mag) - circshift((phix ./ grad_mag), [0, 1]);
            div_y    = (phiy ./ grad_mag) - circshift((phiy ./ grad_mag), [1, 0]);
            phi_temp = phi_temp + (lr * p.tv_weight) * (div_x + div_y);
        end

        % Module 3: Serialized physical boundary constraints (L1 damping + non-positivity)
        if cfg.phys
            bg_vals = phi_temp(ops.background_mask);
            phi_temp(ops.background_mask) = min(bg_vals + p.l1_shrinkage, 0);
            phi_new = min(phi_temp, 0);
        else
            phi_new = phi_temp;
        end

        % Monotonic energy check and adaptive FISTA update
        u_new          = exp(p.mu_val * phi_new + 1i * phi_new);
        I_new          = abs(ops.Prop_Fwd(u_new)).^2;
        res_new        = I_new(ops.core_N, ops.core_M) - I_meas;
        curr_data_loss = 0.5 * sum(res_new(:).^2);

        if cfg.tv
            curr_loss = curr_data_loss + p.tv_weight * calc_charbonnier_tv(phi_new, p.charbonnier_beta);
        else
            curr_loss = curr_data_loss;
        end

        if curr_loss > loss_prev
            t  = 1;
            lr = max(lr * 0.5, 1e-5);
            phi_y = phi_prev;
            data_loss_hist(iter) = double(ops.toHost(data_loss_prev));
        else
            lr             = min(lr * 1.1, 1.0);
            loss_prev      = curr_loss;
            data_loss_prev = curr_data_loss;
            data_loss_hist(iter) = double(ops.toHost(curr_data_loss));

            t_new    = (1 + sqrt(1 + 4 * t^2)) / 2;
            phi_y    = phi_new + ((t - 1) / t_new) * (phi_new - phi_prev);
            t        = t_new;
            phi_prev = phi_new;
        end
    end

    phi_est      = ops.toHost(phi_prev(ops.core_N, ops.core_M));
    elapsed_time = toc(iter_timer);
end

function tv_val = calc_charbonnier_tv(phi, beta)
    phix   = circshift(phi, [0, -1]) - phi;
    phiy   = circshift(phi, [-1, 0]) - phi;
    tv_val = sum(sum(sqrt(phix.^2 + phiy.^2 + beta^2)));
end

function [use_gpu, toDevice, toHost] = init_compute_device()
    use_gpu = false;
    try
        if exist('canUseGPU', 'file') && canUseGPU()
            use_gpu = true;
        elseif gpuDeviceCount() > 0
            use_gpu = true;
        end
    catch
        use_gpu = false;
    end

    if use_gpu
        dev = gpuDevice();
        fprintf('Compute device: GPU acceleration enabled (%s)\n', dev.Name);
        toDevice = @(x) gpuArray(x);
        toHost   = @(x) gather(x);
    else
        fprintf('Compute device: No compatible GPU detected; running on CPU.\n');
        toDevice = @(x) x;
        toHost   = @(x) x;
    end
end
