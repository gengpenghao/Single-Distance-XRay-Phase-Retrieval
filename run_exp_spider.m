% =========================================================================
% Experimental Benchmark: Weakly Absorbing Spider Attachment Hair
% =========================================================================
% Reproduces the five-method experimental comparison on the 2048x2048 DESY
% PETRA III (P05 beamline) synchrotron hologram of a spider attachment hair
% (Main Text, Fig. 4; Supplementary Material, Sec. S7, Table S2(b), Fig. S10(b)).
%
% Input dataset:
%   Download 'spider_hair.tiff' from the public SelfPhish repository:
%   https://github.com/XYangXRay/selfphish (or Zenodo: 16413563)
%   and place it in: ./data/spider_hair.tiff
%
% Requirements: MATLAB R2020b or later (tested on R2022b), Image Processing
% Toolbox, Statistics and Machine Learning Toolbox. Optional: Parallel
% Computing Toolbox with a CUDA-enabled GPU (automatically falls back to CPU).
% =========================================================================

clear; clc; close all;

%% 1. Physical Parameters and Paths
file_path = fullfile('.', 'data', 'spider_hair.tiff');
save_dir  = fullfile('.', 'results', 'exp_spider');
if ~exist(save_dir, 'dir'), mkdir(save_dir); end

if ~exist(file_path, 'file')
    error(['Input hologram not found: %s\n' ...
           'Please download spider_hair.tiff from the SelfPhish benchmark repository\n' ...
           '(https://github.com/XYangXRay/selfphish or Zenodo: 16413563) and place it in ./data/'], ...
           file_path);
end

% Nominal wavelength (0.11 nm) from Table 1 of Yang et al., Opt. Express 33, 35832 (2025)
% Note: Exact 11 keV wavelength (0.1127 nm) corresponds to NF = 7.72e-5.
lambda   = 0.11e-9;   % Wavelength (m)
z        = 0.0789;    % Effective propagation distance (m)
dx       = 26.2e-9;   % Effective pixel size (m)
mu_val   = 0.001;     % Physical absorption-to-phase ratio (beta / delta)
max_iter = 50;        % Number of iterations

fprintf('========================================================================\n');
fprintf('Dataset: Spider Attachment Hair | E = 11 keV | mu = %.3f | z = %.4f m\n', mu_val, z);
fprintf('========================================================================\n');

% Automatic GPU/CPU detection
[use_gpu, toDevice, toHost] = init_compute_device();

%% 2. Load Hologram and Normalize to Reference Intensity
try
    I_meas_cpu = double(imread(file_path));
catch
    I_meas_cpu = read_tiff_raw(file_path);
end
if ndims(I_meas_cpu) == 3, I_meas_cpu = mean(I_meas_cpu, 3); end

bg_region  = I_meas_cpu(1:50, 1:50);
I_meas_cpu = I_meas_cpu / median(bg_region(:));

[N, M] = size(I_meas_cpu);
I_meas = toDevice(I_meas_cpu);
fprintf('Loaded hologram dimensions: %d x %d pixels\n', N, M);

%% 3. Symmetric Padding and Paraxial Fresnel Operators
pad_N  = round(N / 2);
pad_M  = round(M / 2);
N_pad  = N + 2 * pad_N;
M_pad  = M + 2 * pad_M;
core_N = pad_N+1 : pad_N+N;
core_M = pad_M+1 : pad_M+M;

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
fprintf('>>> [1/5] Running TIE (Paganin, tuned mu = 0.04)...\n');
t0 = tic;
% Empirically tuned mu = 0.04 for linearized TIE comparison (Supplemental Table S1 of Yang et al., 2025)
mu_tie_disp         = 0.04;
filter_paganin_disp = 1 ./ (1 + (lambda * z / (4 * pi * mu_tie_disp)) * k2_tie);
I_filtered_disp     = real(ifft2(ifftshift(fftshift(fft2(I_meas_pad)) .* filter_paganin_disp)));
phi_tie             = toHost((1 / (2 * mu_tie_disp)) * log(max(I_filtered_disp(core_N, core_M), 1e-6)));
time_tie            = toc(t0);

% Physical-ratio TIE initialization (mu = 0.001) for iterative solvers
filter_paganin = 1 ./ (1 + (lambda * z / (4 * pi * mu_val)) * k2_tie);
I_filtered     = real(ifft2(ifftshift(fftshift(fft2(I_meas_pad)) .* filter_paganin)));
phi_tie_pad    = min((1 / (2 * mu_val)) * log(max(I_filtered, 1e-6)), 0);
clear filter_paganin_disp I_filtered_disp filter_paganin I_filtered;

%% 5. Method 2: MBA (Modified Bronnikov Algorithm, tuned mu = 0.04)
fprintf('>>> [2/5] Running MBA (Bronnikov, tuned mu = 0.04)...\n');
t0          = tic;
mu_mba      = 0.04;
alpha_mba   = 2 * mu_mba;
F_contrast  = fftshift(fft2(I_meas_pad - 1));
filter_mba  = 1 ./ (2 * pi * lambda * z * f2 + alpha_mba);
phi_mba_pad = real(ifft2(ifftshift(F_contrast .* filter_mba)));
phi_mba     = toHost(phi_mba_pad(core_N, core_M));
time_mba    = toc(t0);

%% 6. Method 3: Single-Distance CTF (Tikhonov-Regularized sCTF, mu = 0.001)
fprintf('>>> [3/5] Running Single-distance CTF (sCTF, mu = 0.001)...\n');
t0          = tic;
chi         = pi * lambda * z * f2;
ctf_term    = sin(chi) + mu_val * cos(chi);
alpha_low   = 1e-3;
alpha_high  = 5e-2;
f_norm      = sqrt(f2) / max(sqrt(f2(:)));
alpha_ctf   = alpha_low + (alpha_high - alpha_low) * (f_norm.^2);
filter_ctf  = (2 * ctf_term) ./ (4 * (ctf_term.^2) + alpha_ctf);
phi_ctf_pad = real(ifft2(ifftshift(F_contrast .* filter_ctf)));
phi_ctf     = toHost(phi_ctf_pad(core_N, core_M));
time_ctf    = toc(t0);
clear F_contrast filter_mba filter_ctf phi_mba_pad phi_ctf_pad chi ctf_term f_norm alpha_ctf;

%% 7. Method 4: Standard FISTA + L1-TV (mu = 0.001)
fprintf('>>> [4/5] Running Standard FISTA-TV (%d iterations)...\n', max_iter);
t0            = tic;
lr_std        = 0.02;
tv_w_std      = 0.002;
eps_l1        = 1e-8;
phi_y         = phi_tie_pad;
phi_prev      = phi_tie_pad;
t_fista       = 1;
loss_hist_std = zeros(max_iter, 1);

for iter = 1:max_iter
    u_pad    = exp(mu_val * phi_y + 1i * phi_y);
    psi_z    = Prop_Fwd(u_pad);
    res_pad  = abs(psi_z).^2 - I_meas_pad;
    res_core = res_pad(core_N, core_M);
    loss_hist_std(iter) = double(toHost(0.5 * sum(res_core(:).^2)));

    g_pad    = Prop_Inv(res_pad .* psi_z);
    grad_raw = 2 * (mu_val * real(g_pad .* conj(u_pad)) + imag(g_pad .* conj(u_pad)));
    phi_temp = phi_y - lr_std * grad_raw;

    % Standard L1-TV update
    phix    = circshift(phi_temp, [0, -1]) - phi_temp;
    phiy    = circshift(phi_temp, [-1, 0]) - phi_temp;
    gmag    = sqrt(phix.^2 + phiy.^2 + eps_l1);
    div_x   = (phix ./ gmag) - circshift((phix ./ gmag), [0, 1]);
    div_y   = (phiy ./ gmag) - circshift((phiy ./ gmag), [1, 0]);
    phi_new = phi_temp + tv_w_std * (div_x + div_y);

    % Standard Nesterov momentum
    t_new    = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
    phi_y    = phi_new + ((t_fista - 1) / t_new) * (phi_new - phi_prev);
    t_fista  = t_new;
    phi_prev = phi_new;
end
phi_fista_tv  = toHost(phi_prev(core_N, core_M));
time_fista_tv = toc(t0);
clear phi_y phi_prev phi_new phi_temp u_pad psi_z g_pad res_pad res_core grad_raw phix phiy gmag div_x div_y;

%% 8. Method 5: Proposed Framework (Full, mu = 0.001)
fprintf('>>> [5/5] Running Proposed Framework (%d iterations)...\n', max_iter);
t0               = tic;
f_nyquist        = 1 / (2 * dx);
sigma_freq       = 0.3 * f_nyquist;
filter_grad      = exp(-f2 / (2 * sigma_freq^2));
background_mask  = phi_tie_pad > -0.05;

lr               = 0.05;
tv_weight        = 0.002;
charbonnier_beta = 0.01;
l1_shrinkage     = 0.005;

phi_y          = phi_tie_pad;
phi_prev       = phi_tie_pad;
t_fista        = 1;
loss_hist_prop = zeros(max_iter, 1);

u_init    = exp(mu_val * phi_tie_pad + 1i * phi_tie_pad);
res_init  = abs(Prop_Fwd(u_init)).^2;
res_init  = res_init(core_N, core_M) - I_meas;
loss_prev = double(toHost(0.5 * sum(res_init(:).^2)));
clear u_init res_init;

for iter = 1:max_iter
    u_pad         = exp(mu_val * phi_y + 1i * phi_y);
    psi_z         = Prop_Fwd(u_pad);
    g_pad         = Prop_Inv((abs(psi_z).^2 - I_meas_pad) .* psi_z);
    grad_data_raw = 2 * (mu_val * real(g_pad .* conj(u_pad)) + imag(g_pad .* conj(u_pad)));
    grad_data     = real(ifft2(ifftshift(fftshift(fft2(grad_data_raw)) .* filter_grad)));

    phi_temp = phi_y - lr * grad_data;

    % Edge-preserving Charbonnier TV update (decoupled fixed step)
    phix     = circshift(phi_temp, [0, -1]) - phi_temp;
    phiy     = circshift(phi_temp, [-1, 0]) - phi_temp;
    grad_mag = sqrt(phix.^2 + phiy.^2 + charbonnier_beta^2);
    div_x    = (phix ./ grad_mag) - circshift((phix ./ grad_mag), [0, 1]);
    div_y    = (phiy ./ grad_mag) - circshift((phiy ./ grad_mag), [1, 0]);
    phi_temp = phi_temp + tv_weight * (div_x + div_y);

    % Serialized L1 background damping and global non-positivity projection
    bg_vals = phi_temp(background_mask);
    phi_temp(background_mask) = min(bg_vals + l1_shrinkage, 0);
    phi_new = min(phi_temp, 0);

    % Monotonic core-FOV data-fidelity check and adaptive FISTA update
    u_new        = exp(mu_val * phi_new + 1i * phi_new);
    res_new      = abs(Prop_Fwd(u_new)).^2;
    res_new      = res_new(core_N, core_M) - I_meas;
    current_loss = double(toHost(0.5 * sum(res_new(:).^2)));

    if current_loss > loss_prev
        t_fista              = 1;
        lr                   = max(lr * 0.5, 1e-3);
        phi_y                = phi_prev;
        loss_hist_prop(iter) = loss_prev;
    else
        lr                   = min(lr * 1.05, 0.2);
        loss_prev            = current_loss;
        loss_hist_prop(iter) = current_loss;

        t_new    = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
        phi_y    = phi_new + ((t_fista - 1) / t_new) * (phi_new - phi_prev);
        t_fista  = t_new;
        phi_prev = phi_new;
    end

    if mod(iter, 25) == 0
        fprintf('  Iter %d/%d | Data Loss: %.4e | LR: %.4f\n', iter, max_iter, loss_prev, lr);
    end
end
phi_proposed  = toHost(phi_prev(core_N, core_M));
time_proposed = toc(t0);
clear phi_y phi_prev phi_new phi_temp u_pad psi_z g_pad u_new res_new grad_data_raw grad_data;

%% 9. Quantitative Experimental Evaluation (Supplementary Table S2b)
names       = {'TIE (Paganin)', 'MBA (Bronnikov)', 'Single-dist CTF', 'Standard FISTA-TV', 'Proposed (Full)'};
phis        = {phi_tie, phi_mba, phi_ctf, phi_fista_tv, phi_proposed};
times       = [time_tie, time_mba, time_ctf, time_fista_tv, time_proposed];
holo_rmse_v = zeros(1, 5);
bg_std_v    = zeros(1, 5);
bg_mean_v   = zeros(1, 5);
min_phi_v   = zeros(1, 5);

fprintf('\n====================================================================================================\n');
fprintf('                  Spider Attachment Hair Experimental Benchmark (2048x2048)                         \n');
fprintf('====================================================================================================\n');
fprintf('%-20s | %-12s | %-12s | %-12s | %-12s | %-10s\n', ...
        'Method', 'Holo RMSE', 'BG Std(rad)', 'BG Mean(rad)', 'Min Phi(rad)', 'Time (s)');
fprintf('---------------------|--------------|--------------|--------------|--------------|------------\n');
for i = 1:5
    p              = double(phis{i});
    p_pad          = padarray(toDevice(p), [pad_N, pad_M], 'symmetric', 'both');
    I_sim          = abs(Prop_Fwd(exp(mu_val * p_pad + 1i * p_pad))).^2;
    diff_I         = I_sim(core_N, core_M) - I_meas;
    holo_rmse_v(i) = sqrt(double(toHost(mean(diff_I(:).^2))));

    bg_roi       = p(50:350, 1650:1950); % Pure-vacuum ROI (upper-right corner)
    bg_std_v(i)  = std(bg_roi(:));
    bg_mean_v(i) = mean(bg_roi(:));
    min_phi_v(i) = prctile(p(:), 0.05);
    fprintf('%-20s | %-12.4e | %-12.4e | %-12.4e | %-12.3f | %-10.3f\n', ...
            names{i}, holo_rmse_v(i), bg_std_v(i), bg_mean_v(i), min_phi_v(i), times(i));
end
fprintf('====================================================================================================\n');

T = table(names', holo_rmse_v', bg_std_v', bg_mean_v', min_phi_v', times', ...
    'VariableNames', {'Method', 'Holo_RMSE', 'BG_Std_rad', 'BG_Mean_rad', 'Min_Phi_rad', 'Time_s'});
writetable(T, fullfile(save_dir, 'Spider_Benchmark_Metrics.csv'));

%% 10. Export Reconstructions (8-bit & 32-bit TIFFs), Colorbar, and Figures
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');

disp_range = [-2, 0];

file_names = {
    '01_Raw_Hologram', ...
    '02_TIE_Paganin', ...
    '03_MBA_Bronnikov', ...
    '04_Single_dist_CTF', ...
    '05_Standard_FISTA_TV', ...
    '06_Proposed_Full'
};

holo_low  = prctile(I_meas_cpu(:), 0.5);
holo_high = prctile(I_meas_cpu(:), 99.5);
holo_norm = min(max((I_meas_cpu - holo_low) / (holo_high - holo_low), 0), 1);
save_8bit_tif_raw(uint8(round(holo_norm * 255)), fullfile(save_dir, [file_names{1}, '.tif']));

for i = 1:5
    p_norm = (double(phis{i}) - disp_range(1)) / (disp_range(2) - disp_range(1));
    p_norm = min(max(p_norm, 0), 1);
    save_8bit_tif_raw(uint8(round(p_norm * 255)), fullfile(save_dir, [file_names{i+1}, '.tif']));
    save_32bit_tif_raw(single(phis{i}), fullfile(save_dir, [file_names{i+1}, '_32bit.tif']));
end

% Standalone colorbar
fig_cb = figure('Position', [100, 100, 180, 500], 'Color', 'w', 'Visible', 'off');
ax_cb  = axes(fig_cb);
colormap(ax_cb, gray); clim(ax_cb, disp_range); axis(ax_cb, 'off');
cb                  = colorbar(ax_cb);
cb.Label.String     = 'Phase (rad)';
cb.Label.FontName   = 'Times New Roman';
cb.Label.FontSize   = 14;
cb.Label.FontWeight = 'bold';
cb.FontName         = 'Times New Roman';
cb.FontSize         = 12;
cb.Ticks            = [-2, -1.5, -1, -0.5, 0];
cb.Position         = [0.25, 0.08, 0.16, 0.84];
exportgraphics(fig_cb, fullfile(save_dir, '00_Colorbar.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig_cb);

% Overview 2x3 comparison figure
fig_2d     = figure('Position', [50, 80, 1500, 780], 'Color', 'w');
all_titles = {'(a) Measured Hologram', '(b) TIE (Paganin)', '(c) MBA (Bronnikov)', ...
              '(d) Single-dist CTF', '(e) Standard FISTA-TV', '(f) Proposed (Full)'};
subplot(2, 3, 1);
imagesc(I_meas_cpu); colormap(gca, gray); axis image off; clim([holo_low, holo_high]);
title(all_titles{1}, 'FontSize', 13, 'FontWeight', 'bold');
cb1 = colorbar; cb1.Label.String = 'Normalized Intensity';

for i = 1:5
    subplot(2, 3, i+1);
    imagesc(phis{i}); colormap(gca, gray); axis image off; clim(disp_range);
    title(all_titles{i+1}, 'FontSize', 13, 'FontWeight', 'bold');
    cb2 = colorbar; cb2.Label.String = 'Phase (rad)';
end
exportgraphics(fig_2d, fullfile(save_dir, 'Spider_Benchmark_Comparison.png'), 'Resolution', 300);

% Experimental convergence trajectory (Supplementary Fig. S10b)
fig_conv = figure('Position', [150, 150, 680, 480], 'Color', 'w');
semilogy(1:max_iter, loss_hist_std, '--', 'LineWidth', 2.0, 'Color', [0.85, 0.33, 0.10], ...
         'DisplayName', 'Standard FISTA-TV'); hold on;
semilogy(1:max_iter, loss_hist_prop, '-', 'LineWidth', 2.2, 'Color', [0.00, 0.45, 0.74], ...
         'DisplayName', 'Proposed (Full)');
grid on;
xlabel('Iteration', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('Data Fidelity Loss (log scale)', 'FontSize', 13, 'FontWeight', 'bold');
title('Convergence on Experimental Spider Hair Hologram', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 11);
exportgraphics(fig_conv, fullfile(save_dir, 'Spider_Convergence_Comparison.png'), 'Resolution', 300);

fprintf('\nSpider attachment hair benchmark complete. Results saved to: %s\n', save_dir);

%% ========================================================================
%  Local Helper Functions
% =========================================================================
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
    [H, W] = size(img);
    fid = fopen(filename, 'w', 'ieee-le');
    if fid == -1, error('Failed to create file: %s', filename); end
    fwrite(fid, 'II', 'char'); fwrite(fid, 42, 'uint16'); fwrite(fid, 8, 'uint32');
    data_offset = 134;
    tags = [256,4,1,W; 257,4,1,H; 258,3,1,8; 259,3,1,1; 262,3,1,1; ...
            273,4,1,data_offset; 277,3,1,1; 278,4,1,H; 279,4,1,H*W; 296,3,1,1];
    fwrite(fid, size(tags, 1), 'uint16');
    for k = 1:size(tags, 1)
        fwrite(fid, tags(k, 1), 'uint16'); fwrite(fid, tags(k, 2), 'uint16');
        fwrite(fid, tags(k, 3), 'uint32'); fwrite(fid, tags(k, 4), 'uint32');
    end
    fwrite(fid, 0, 'uint32'); fwrite(fid, img', 'uint8'); fclose(fid);
end

function save_32bit_tif_raw(img, filename)
    img    = single(img);
    [H, W] = size(img);
    fid = fopen(filename, 'w', 'ieee-le');
    if fid == -1, error('Failed to create file: %s', filename); end
    fwrite(fid, 'II', 'char'); fwrite(fid, 42, 'uint16'); fwrite(fid, 8, 'uint32');
    data_offset = 146;
    tags = [256,4,1,W; 257,4,1,H; 258,3,1,32; 259,3,1,1; 262,3,1,1; ...
            273,4,1,data_offset; 277,3,1,1; 278,4,1,H; 279,4,1,H*W*4; ...
            296,3,1,1; 339,3,1,3];
    fwrite(fid, size(tags, 1), 'uint16');
    for k = 1:size(tags, 1)
        fwrite(fid, tags(k, 1), 'uint16'); fwrite(fid, tags(k, 2), 'uint16');
        fwrite(fid, tags(k, 3), 'uint32'); fwrite(fid, tags(k, 4), 'uint32');
    end
    fwrite(fid, 0, 'uint32'); fwrite(fid, img', 'single'); fclose(fid);
end

function img = read_tiff_raw(filename)
    % Portable fallback uncompressed TIFF reader
    fid = fopen(filename, 'r', 'ieee-le');
    if fid == -1, error('Failed to open file: %s', filename); end
    endian = char(fread(fid, 2, 'char')');
    if strcmp(endian, 'MM')
        fclose(fid);
        fid = fopen(filename, 'r', 'ieee-be');
        fread(fid, 2, 'char');
    end
    fread(fid, 1, 'uint16');
    ifd_offset = fread(fid, 1, 'uint32');
    fseek(fid, ifd_offset, 'bof');
    num_entries = fread(fid, 1, 'uint16');
    W = 0; H = 0; bps = 16; fmt = 1; strip_offsets = []; strip_counts = [];
    for k = 1:num_entries
        tag = fread(fid, 1, 'uint16'); type = fread(fid, 1, 'uint16'); count = fread(fid, 1, 'uint32');
        val_pos = ftell(fid);
        if type == 3 && count == 1, val = fread(fid, 1, 'uint16');
        else, val = fread(fid, 1, 'uint32'); end
        switch tag
            case 256, W = val;
            case 257, H = val;
            case 258, bps = val;
            case 273
                if count == 1, strip_offsets = val;
                else, fseek(fid, val, 'bof'); strip_offsets = fread(fid, count, 'uint32'); end
            case 279
                if count == 1, strip_counts = val;
                else, fseek(fid, val, 'bof'); strip_counts = fread(fid, count, 'uint32'); end
            case 339, fmt = val;
        end
        fseek(fid, val_pos + 4, 'bof');
    end
    if fmt == 3 && bps == 32, dtype = 'single';
    elseif fmt == 3 && bps == 64, dtype = 'double';
    elseif bps == 8, dtype = 'uint8';
    else, dtype = 'uint16'; end
    raw_vec = zeros(W * H, 1); idx = 1;
    for s = 1:length(strip_offsets)
        fseek(fid, strip_offsets(s), 'bof');
        chunk = double(fread(fid, strip_counts(s)/(bps/8), dtype));
        raw_vec(idx : idx+length(chunk)-1) = chunk; idx = idx + length(chunk);
    end
    fclose(fid);
    img = reshape(raw_vec, [W, H])';
end
