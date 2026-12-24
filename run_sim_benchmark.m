% =========================================================================
% Numerical Simulation Benchmark: Five Single-Distance Phase Retrieval Methods
% =========================================================================
% Reproduces the primary simulation comparison (Main Text, Fig. 2 and Table I)
% on the multiscale Shepp-Logan phantom under an inverse-crime-free protocol
% (2x oversampled forward Fresnel propagation, 2x2 detector pixel binning,
% and 1e5 photons/pixel Poisson shot noise; NF = 0.1).
%
% Benchmarked methods:
%   1. TIE (Paganin)      : Single-material Transport of Intensity Equation
%   2. MBA (Bronnikov)    : Modified Bronnikov Algorithm
%   3. Single-dist CTF    : Tikhonov-regularized single-distance CTF
%   4. Standard FISTA-TV  : FISTA with standard L1-TV (no Sobolev/boundary priors)
%   5. Proposed (Full)    : Sobolev-preconditioned Wirtinger + serialized priors
%
% Requirements: MATLAB R2020b or later (tested on R2022b), Image Processing
% Toolbox, Statistics and Machine Learning Toolbox. Optional: Parallel
% Computing Toolbox with a CUDA-enabled GPU (automatically falls back to CPU).
% =========================================================================

clear; clc; close all;
rng(42); % Fix random seed for reproducibility

%% 1. Physical Parameters and Output Directory
lambda     = 1e-10;   % X-ray wavelength (1 Angstrom = 0.1 nm)
z          = 0.1;     % Propagation distance (m), yielding NF = 0.1
dx         = 1e-6;    % Detector pixel size (1 um)
mu_val     = 0.02;    % Absorption-to-phase ratio (beta / delta)
N          = 512;     % Reconstruction grid height (pixels)
M          = 512;     % Reconstruction grid width (pixels)
N0_photons = 1e5;     % Incident photon flux (photons/pixel)

save_dir = fullfile('.', 'results', 'sim_benchmark');
tif_dir  = fullfile(save_dir, 'tifs');
if ~exist(save_dir, 'dir'), mkdir(save_dir); end
if ~exist(tif_dir,  'dir'), mkdir(tif_dir);  end

% Automatic GPU/CPU detection
[use_gpu, toDevice, toHost] = init_compute_device();

%% 2. Inverse-Crime-Free Forward Hologram Generation (2x Oversampling + 2x2 Binning)
fprintf('Generating synthetic hologram on 2x oversampled grid (%dx%d)...\n', 2*N, 2*M);
oversample = 2;
N_fine     = N * oversample;
M_fine     = M * oversample;
dx_fine    = dx / oversample;

phi_true_fine = -2 * phantom('Modified Shepp-Logan', N_fine);
phi_true_cpu  = squeeze(mean(mean(reshape(phi_true_fine, oversample, N, oversample, M), 1), 3));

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

% 2x2 detector pixel binning + Poisson shot noise
I_meas_clean_cpu = squeeze(mean(mean(reshape(I_fine_core, oversample, N, oversample, M), 1), 3));
measured_photons = poissrnd(I_meas_clean_cpu * N0_photons);
I_meas_cpu       = max(measured_photons / N0_photons, 0);

%% 3. Coarse-Grid Inversion Operators (512x512 with Symmetric Padding)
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
f2     = fx.^2 + fy.^2;
k2_tie = (2 * pi * fx).^2 + (2 * pi * fy).^2;

H_fwd    = exp(-1i * pi * lambda * z * f2);
H_inv    = conj(H_fwd);
Prop_Fwd = @(U) ifft2(ifftshift(H_fwd .* fftshift(fft2(U))));
Prop_Inv = @(U) ifft2(ifftshift(H_inv .* fftshift(fft2(U))));

%% 4. Method 1: TIE (Paganin)
fprintf('>>> [1/5] Running TIE (Paganin)...\n');
t0 = tic;
filter_paganin = 1 ./ (1 + (lambda * z / (4 * pi * mu_val)) * k2_tie);
I_filtered     = real(ifft2(ifftshift(fftshift(fft2(I_meas_pad)) .* filter_paganin)));
phi_tie_pad    = min((1 / (2 * mu_val)) * log(max(I_filtered, 1e-6)), 0);
phi_tie        = toHost(phi_tie_pad(core_N, core_M));
time_tie       = toc(t0);

%% 5. Method 2: MBA (Modified Bronnikov Algorithm)
fprintf('>>> [2/5] Running MBA (Bronnikov)...\n');
t0 = tic;
alpha_mba   = 2 * mu_val;
F_contrast  = fftshift(fft2(I_meas_pad - 1));
filter_mba  = 1 ./ (2 * pi * lambda * z * f2 + alpha_mba);
phi_mba_pad = real(ifft2(ifftshift(F_contrast .* filter_mba)));
phi_mba     = toHost(phi_mba_pad(core_N, core_M));
time_mba    = toc(t0);

%% 6. Method 3: Single-Distance CTF (Tikhonov-Regularized sCTF)
fprintf('>>> [3/5] Running Single-distance CTF (sCTF)...\n');
t0 = tic;
chi        = pi * lambda * z * f2;
ctf_term   = sin(chi) + mu_val * cos(chi);
alpha_low  = 1e-4;
alpha_high = 1e-2;
f_norm     = sqrt(f2) / max(sqrt(f2(:)));
alpha_ctf  = alpha_low + (alpha_high - alpha_low) * (f_norm.^2);
filter_ctf = (2 * ctf_term) ./ (4 * (ctf_term.^2) + alpha_ctf);
phi_ctf_pad = real(ifft2(ifftshift(F_contrast .* filter_ctf)));
phi_ctf     = toHost(phi_ctf_pad(core_N, core_M));
time_ctf    = toc(t0);

%% 7. Method 4: Standard FISTA + L1-TV
fprintf('>>> [4/5] Running Standard FISTA-TV (150 iterations)...\n');
t0       = tic;
max_iter = 150;
lr_std   = 0.02;  % Fixed step size for standard FISTA without monotonic backtracking
tv_w_std = 0.001;
eps_l1   = 1e-8;  % Small epsilon for standard L1-TV

phi_y = phi_tie_pad; phi_prev = phi_tie_pad; t_fista = 1;
for iter = 1:max_iter
    u_pad    = exp(mu_val * phi_y + 1i * phi_y);
    psi_z    = Prop_Fwd(u_pad);
    res_pad  = abs(psi_z).^2 - I_meas_pad;
    g_pad    = Prop_Inv(res_pad .* psi_z);
    grad_raw = 2 * (mu_val * real(g_pad .* conj(u_pad)) + imag(g_pad .* conj(u_pad)));

    phi_temp = phi_y - lr_std * grad_raw;

    % Standard L1-TV gradient descent step
    phix    = circshift(phi_temp, [0, -1]) - phi_temp;
    phiy    = circshift(phi_temp, [-1, 0]) - phi_temp;
    gmag    = sqrt(phix.^2 + phiy.^2 + eps_l1);
    div_x   = (phix ./ gmag) - circshift((phix ./ gmag), [0, 1]);
    div_y   = (phiy ./ gmag) - circshift((phiy ./ gmag), [1, 0]);
    phi_new = phi_temp + (lr_std * tv_w_std) * (div_x + div_y);

    % Standard Nesterov momentum
    t_new    = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
    phi_y    = phi_new + ((t_fista - 1) / t_new) * (phi_new - phi_prev);
    t_fista  = t_new;
    phi_prev = phi_new;
end
phi_fista_tv  = toHost(phi_prev(core_N, core_M));
time_fista_tv = toc(t0);

%% 8. Method 5: Proposed Framework (Full)
fprintf('>>> [5/5] Running Proposed Framework (150 iterations)...\n');
t0              = tic;
f_nyquist       = 1 / (2 * dx);
filter_grad     = exp(-f2 / (2 * (0.3 * f_nyquist)^2));
background_mask = phi_tie_pad > -0.02;

lr               = 0.05;
tv_weight        = 0.001;
charbonnier_beta = 0.01;
l1_shrinkage     = 0.001;

phi_y = phi_tie_pad; phi_prev = phi_tie_pad; t_fista = 1;

u_init    = exp(mu_val * phi_tie_pad + 1i * phi_tie_pad);
res_init  = abs(Prop_Fwd(u_init)).^2;
res_init  = res_init(core_N, core_M) - I_meas;
loss_prev = 0.5 * sum(res_init(:).^2) + tv_weight * calc_charbonnier_tv(phi_tie_pad, charbonnier_beta);

for iter = 1:max_iter
    u_pad     = exp(mu_val * phi_y + 1i * phi_y);
    psi_z     = Prop_Fwd(u_pad);
    g_pad     = Prop_Inv((abs(psi_z).^2 - I_meas_pad) .* psi_z);
    grad_raw  = 2 * (mu_val * real(g_pad .* conj(u_pad)) + imag(g_pad .* conj(u_pad)));
    grad_data = real(ifft2(ifftshift(fftshift(fft2(grad_raw)) .* filter_grad)));

    phi_temp = phi_y - lr * grad_data;

    % Edge-preserving Charbonnier TV update
    phix     = circshift(phi_temp, [0, -1]) - phi_temp;
    phiy     = circshift(phi_temp, [-1, 0]) - phi_temp;
    gmag     = sqrt(phix.^2 + phiy.^2 + charbonnier_beta^2);
    div_x    = (phix ./ gmag) - circshift((phix ./ gmag), [0, 1]);
    div_y    = (phiy ./ gmag) - circshift((phiy ./ gmag), [1, 0]);
    phi_temp = phi_temp + (lr * tv_weight) * (div_x + div_y);

    % Serialized L1 background damping and global non-positivity projection
    bg_vals = phi_temp(background_mask);
    phi_temp(background_mask) = min(bg_vals + l1_shrinkage, 0);
    phi_new = min(phi_temp, 0);

    % Monotonic energy check and adaptive FISTA update
    u_new     = exp(mu_val * phi_new + 1i * phi_new);
    res_new   = abs(Prop_Fwd(u_new)).^2;
    res_new   = res_new(core_N, core_M) - I_meas;
    curr_loss = 0.5 * sum(res_new(:).^2) + tv_weight * calc_charbonnier_tv(phi_new, charbonnier_beta);

    if curr_loss > loss_prev
        t_fista = 1;
        lr      = max(lr * 0.5, 1e-5);
        phi_y   = phi_prev;
    else
        lr        = min(lr * 1.1, 1.0);
        loss_prev = curr_loss;
        t_new     = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
        phi_y     = phi_new + ((t_fista - 1) / t_new) * (phi_new - phi_prev);
        t_fista   = t_new;
        phi_prev  = phi_new;
    end
end
phi_proposed  = toHost(phi_prev(core_N, core_M));
time_proposed = toc(t0);

%% 9. Quantitative Metrics Summary and CSV Export
names = {'TIE (Paganin)', 'MBA (Bronnikov)', 'Single-dist CTF', 'Standard FISTA-TV', 'Proposed (Full)'};
phis  = {phi_tie, phi_mba, phi_ctf, phi_fista_tv, phi_proposed};
times = [time_tie, time_mba, time_ctf, time_fista_tv, time_proposed];

data_range = max(phi_true_cpu(:)) - min(phi_true_cpu(:));
peak_sq    = data_range^2;
mse_v      = zeros(1, 5);
psnr_v     = zeros(1, 5);
ssim_v     = zeros(1, 5);

fprintf('\n================================================================================\n');
fprintf('         Single-Distance Phase Retrieval Simulation Benchmark (NF = %.3f)       \n', dx^2/(lambda*z));
fprintf('================================================================================\n');
fprintf('%-20s | %-12s | %-10s | %-8s | %-10s\n', 'Method', 'MSE', 'PSNR (dB)', 'SSIM', 'Time (s)');
fprintf('---------------------|--------------|------------|----------|------------\n');
for i = 1:5
    p         = double(phis{i});
    mse_v(i)  = mean((p(:) - phi_true_cpu(:)).^2);
    psnr_v(i) = 10 * log10(peak_sq / mse_v(i));
    ssim_v(i) = ssim(p, phi_true_cpu, 'DynamicRange', data_range);
    fprintf('%-20s | %-12.4e | %-10.2f | %-8.4f | %-10.3f\n', ...
            names{i}, mse_v(i), psnr_v(i), ssim_v(i), times(i));
end
fprintf('================================================================================\n');

T = table(names', mse_v', psnr_v', ssim_v', times', ...
    'VariableNames', {'Method', 'MSE', 'PSNR_dB', 'SSIM', 'Time_s'});
writetable(T, fullfile(save_dir, 'Benchmark_Metrics.csv'));

%% 10. Visualization and Export of 8-bit/32-bit TIFFs and Colorbar
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
disp_range = [-2, 0];

fig_2d     = figure('Position', [50, 100, 1500, 750], 'Color', 'w');
all_titles = {'(a) Ground Truth', '(b) TIE (Paganin)', '(c) MBA (Bronnikov)', ...
              '(d) Single-dist CTF', '(e) Standard FISTA-TV', '(f) Proposed (Full)'};
all_imgs   = [{phi_true_cpu}, phis];

for i = 1:6
    subplot(2, 3, i);
    imagesc(all_imgs{i});
    colormap(gca, flipud(gray)); % 0 rad -> black, -2 rad -> white
    axis image off;
    clim(disp_range);
    title(all_titles{i}, 'FontSize', 13, 'FontWeight', 'bold');
    cb = colorbar; cb.Label.String = 'Phase (rad)'; cb.FontSize = 10;
end
exportgraphics(fig_2d, fullfile(save_dir, 'Benchmark_2D_Comparison.png'), 'Resolution', 300);

% Standalone colorbar
fig_cb = figure('Position', [100, 100, 180, 500], 'Color', 'w', 'Visible', 'off');
ax_cb  = axes(fig_cb);
colormap(ax_cb, flipud(gray));
clim(ax_cb, disp_range);
axis(ax_cb, 'off');
cb                  = colorbar(ax_cb);
cb.Label.String     = 'Phase (rad)';
cb.Label.FontName   = 'Times New Roman';
cb.Label.FontSize   = 14;
cb.Label.FontWeight = 'bold';
cb.FontName         = 'Times New Roman';
cb.FontSize         = 12;
cb.Ticks            = [-2, -1.5, -1, -0.5, 0];
cb.Position         = [0.25, 0.08, 0.16, 0.84];
exportgraphics(fig_cb, fullfile(tif_dir, '00_Colorbar.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig_cb);

% Export individual 8-bit grayscale TIFFs
file_names = {
    '01_Ground_Truth', ...
    '02_TIE_Paganin', ...
    '03_MBA_Bronnikov', ...
    '04_Single_dist_CTF', ...
    '05_Standard_FISTA_TV', ...
    '06_Proposed_Full'
};

for i = 1:6
    img_norm = (double(all_imgs{i}) - disp_range(1)) / (disp_range(2) - disp_range(1));
    img_norm = min(max(img_norm, 0), 1);
    img_8bit = uint8(round((1 - img_norm) * 255)); % Inverted gray: -2 -> 255, 0 -> 0
    save_8bit_tif_raw(img_8bit, fullfile(tif_dir, [file_names{i}, '.tif']));
end

fprintf('\nSimulation benchmark complete. Results saved to: %s\n', save_dir);

%% ========================================================================
%  Local Helper Functions
% =========================================================================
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

function save_8bit_tif_raw(img, filename)
    % Portable baseline uncompressed 8-bit grayscale TIFF writer
    [H, W] = size(img);
    fid = fopen(filename, 'w', 'ieee-le');
    if fid == -1, error('Failed to create file: %s', filename); end
    fwrite(fid, 'II', 'char');
    fwrite(fid, 42, 'uint16');
    fwrite(fid, 8, 'uint32');

    data_offset = 134;
    tags = [
        256, 4, 1, W;
        257, 4, 1, H;
        258, 3, 1, 8;
        259, 3, 1, 1;
        262, 3, 1, 1;
        273, 4, 1, data_offset;
        277, 3, 1, 1;
        278, 4, 1, H;
        279, 4, 1, H * W;
        296, 3, 1, 1
    ];

    fwrite(fid, size(tags, 1), 'uint16');
    for k = 1:size(tags, 1)
        fwrite(fid, tags(k, 1), 'uint16');
        fwrite(fid, tags(k, 2), 'uint16');
        fwrite(fid, tags(k, 3), 'uint32');
        fwrite(fid, tags(k, 4), 'uint32');
    end
    fwrite(fid, 0, 'uint32');
    fwrite(fid, img', 'uint8');
    fclose(fid);
end
