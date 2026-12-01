%% ================================================================
%  FINGERPRINT IMAGE ENHANCEMENT AND PROCESSING USING MATLAB
%  Complete 7-Stage Pipeline
%
%  Based on the supplied project report:
%  7.  Image Acquisition
%  8.  Image Preprocessing / Normalization
%  9.  Gabor Enhancement
%  10. Noise Removal
%  11. Segmentation
%  12. Binarization
%  13. Thinning
%
%  Requires:
%       MATLAB
%       Image Processing Toolbox
%
%  The program:
%       1. Selects a fingerprint image
%       2. Normalizes it
%       3. Estimates orientation
%       4. Estimates ridge frequency
%       5. Performs 16-direction Gabor enhancement
%       6. Removes noise
%       7. Segments the fingerprint ROI
%       8. Compares Otsu, Adaptive and Proposed Gabor binarization
%       9. Thins the fingerprint
%      10. Prunes short spurs
%      11. Detects minutiae candidates using Crossing Number
%      12. Saves all outputs
%
%  Save this entire file as:
%       fingerprint_pipeline.m
%
%  Then run:
%       fingerprint_pipeline
%
% ================================================================

clear;
close all;
clc;

%% ===================== 1. SELECT IMAGE ============================

fprintf('\n=============================================\n');
fprintf(' FINGERPRINT IMAGE PROCESSING SYSTEM\n');
fprintf('=============================================\n');

[fileName, filePath] = uigetfile( ...
    {'*.tif;*.tiff;*.bmp;*.png;*.jpg;*.jpeg', ...
     'Fingerprint Images (*.tif, *.bmp, *.png, *.jpg)'}, ...
    'Select a fingerprint image');

if isequal(fileName,0)
    fprintf('No image selected. Program stopped.\n');
    return;
end

inputFile = fullfile(filePath,fileName);

fprintf('\nSelected image:\n%s\n',inputFile);

%% ===================== 2. PARAMETERS ==============================

% Normalization parameters from the report
M0 = 100;
V0 = 100;

% Gabor parameters from the report
N_ORIENT = 16;             % 16 orientations
GABOR_SIGMA = 4;           % sigma = 4 pixels
DEFAULT_FREQ = 1/9;        % cycles/pixel

% Segmentation
BLOCK = 16;                % 16 x 16 blocks

% Noise removal
MEDIAN_SIZE = 3;           % 3 x 3 median filter
MIN_OBJECT = 30;           % remove objects < 30 pixels
MIN_HOLE = 20;              % fill holes < 20 pixels

% Thinning / spur pruning
SPUR_LENGTH = 8;           % remove branches <= 8 pixels

%% ===================== 3. CREATE OUTPUT FOLDER ====================

outputFolder = fullfile(filePath,'Fingerprint_Results');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

fprintf('\nResults will be saved in:\n%s\n',outputFolder);

%% ===================== 4. IMAGE ACQUISITION =======================

fprintf('\n[1/7] Image acquisition...\n');

original = imread(inputFile);

% Convert RGB to grayscale
if ndims(original) == 3
    originalGray = rgb2gray(original);
else
    originalGray = original;
end

% Convert to double
originalGray = im2double(originalGray);

% Check image
if isempty(originalGray) || all(originalGray(:)==originalGray(1))
    error('The selected image is empty or has no useful intensity variation.');
end

fprintf('Image size: %d x %d pixels\n', ...
    size(originalGray,1), size(originalGray,2));

%% ===================== 5. PREPROCESSING ============================

fprintf('[2/7] Image preprocessing / normalization...\n');

normalized = normalizeFingerprint(originalGray,M0,V0);

%% ===================== 6. ORIENTATION FIELD =======================

fprintf('[3/7] Estimating ridge orientation...\n');

[orientation, coherence] = orientationField(normalized,8);

%% ===================== 7. RIDGE FREQUENCY =========================

fprintf('Estimating ridge frequency...\n');

frequency = estimateFrequency(normalized,DEFAULT_FREQ);

fprintf('Estimated ridge frequency: %.5f cycles/pixel\n',frequency);

%% ===================== 8. GABOR ENHANCEMENT ========================

fprintf('[4/7] Gabor enhancement...\n');

gaborFilters = createGaborBank( ...
    frequency,GABOR_SIGMA,N_ORIENT);

enhanced = gaborEnhancement( ...
    normalized,orientation,gaborFilters);

%% ===================== 9. NOISE REMOVAL ============================

fprintf('[5/7] Noise removal...\n');

denoised = medfilt2(enhanced, ...
    [MEDIAN_SIZE MEDIAN_SIZE]);

%% ===================== 10. SEGMENTATION ============================

fprintf('[6/7] Fingerprint segmentation...\n');

roiMask = segmentFingerprint(denoised,BLOCK);

%% ===================== 11. BINARIZATION ============================

fprintf('[7/7] Binarization and thinning...\n');

% ------------------------------------------------------------
% A. OTSU BASELINE
% ------------------------------------------------------------
otsuBinary = binarizeOtsu(denoised);
otsuBinary = cleanBinary(otsuBinary,MIN_OBJECT,MIN_HOLE);
otsuBinary = otsuBinary & roiMask;

% ------------------------------------------------------------
% B. ADAPTIVE BASELINE
% ------------------------------------------------------------
adaptiveBinary = binarizeAdaptive(denoised);
adaptiveBinary = cleanBinary( ...
    adaptiveBinary,MIN_OBJECT,MIN_HOLE);
adaptiveBinary = adaptiveBinary & roiMask;

% ------------------------------------------------------------
% C. PROPOSED GABOR METHOD
% ------------------------------------------------------------
% Gabor kernels are zero mean, so zero is used as threshold.
proposedBinary = enhanced < 0;

proposedBinary = cleanBinary( ...
    proposedBinary,MIN_OBJECT,MIN_HOLE);

proposedBinary = proposedBinary & roiMask;

%% ===================== 12. THINNING ================================

fprintf('Thinning proposed binary fingerprint...\n');

skeleton = bwmorph(proposedBinary,'thin',Inf);

%% ===================== 13. SPUR PRUNING ============================

fprintf('Pruning short skeleton branches...\n');

prunedSkeleton = pruneSpurs(skeleton,SPUR_LENGTH);

%% ===================== 14. MINUTIAE CANDIDATES =====================

fprintf('Detecting minutiae candidates...\n');

[endingsRaw,bifurcationsRaw] = ...
    crossingNumber(skeleton,roiMask);

[endingsPruned,bifurcationsPruned] = ...
    crossingNumber(prunedSkeleton,roiMask);

%% ===================== 15. QUALITY MEASURES ========================

fprintf('\nCalculating quality measurements...\n');

roiPixels = max(nnz(roiMask),1);

roiRatio = nnz(roiMask)/numel(roiMask);

meanCoherence = mean(coherence(roiMask));

ridgeDensity = nnz(proposedBinary)/roiPixels;

CC = bwconncomp(prunedSkeleton,8);
fragmentCount = CC.NumObjects;

fragmentsPer10000 = ...
    10000*fragmentCount/roiPixels;

rawMinutiae = endingsRaw + bifurcationsRaw;

prunedMinutiae = endingsPruned + bifurcationsPruned;

%% ===================== 16. DISPLAY MAIN PIPELINE ===================

figure('Name','Fingerprint Processing Pipeline', ...
       'NumberTitle','off', ...
       'Color','w');

subplot(2,4,1);
imshow(originalGray,[]);
title('1. Acquired');

subplot(2,4,2);
imshow(normalized,[]);
title('2. Normalized');

subplot(2,4,3);
imshow(enhanced,[]);
title('3. Gabor Enhanced');

subplot(2,4,4);
imshow(denoised,[]);
title('4. Noise Removed');

subplot(2,4,5);
imshow(roiMask);
title('5. Segmented ROI');

subplot(2,4,6);
imshow(proposedBinary);
title('6. Binarized');

subplot(2,4,7);
imshow(skeleton);
title('7. Thinned');

subplot(2,4,8);
imshow(prunedSkeleton);
title('8. Pruned Skeleton');

sgtitle('Fingerprint Image Processing Pipeline');

%% ===================== 17. BINARIZATION COMPARISON ================

figure('Name','Binarization Comparison', ...
       'NumberTitle','off', ...
       'Color','w');

subplot(2,3,1);
imshow(otsuBinary);
title('Otsu Binary');

subplot(2,3,2);
imshow(adaptiveBinary);
title('Adaptive Binary');

subplot(2,3,3);
imshow(proposedBinary);
title('Proposed Gabor Binary');

subplot(2,3,4);
imshow(bwmorph(otsuBinary,'thin',Inf));
title('Otsu Skeleton');

subplot(2,3,5);
imshow(bwmorph(adaptiveBinary,'thin',Inf));
title('Adaptive Skeleton');

subplot(2,3,6);
imshow(prunedSkeleton);
title('Proposed Skeleton');

sgtitle('Binarization and Skeleton Comparison');

%% ===================== 18. ORIENTATION FIELD =======================

figure('Name','Orientation Field', ...
       'NumberTitle','off', ...
       'Color','w');

imshow(normalized,[]);
hold on;

step = 16;

[H,W] = size(normalized);

rows = 1:step:H;
cols = 1:step:W;

[XX,YY] = meshgrid(cols,rows);

ThetaSample = orientation(rows,cols);

% Ridge direction vectors
U = cos(ThetaSample);
V = -sin(ThetaSample);

quiver(XX,YY,U,V,0.5,'r','LineWidth',0.8);

title('Estimated Fingerprint Ridge Orientation');
hold off;

%% ===================== 19. MINUTIAE VISUALIZATION ==================

figure('Name','Minutiae Candidates', ...
       'NumberTitle','off', ...
       'Color','w');

imshow(prunedSkeleton);
hold on;

% Get minutiae locations
[endMask,bifMask] = crossingNumberMasks( ...
    prunedSkeleton,roiMask);

[yEnd,xEnd] = find(endMask);
[yBif,xBif] = find(bifMask);

plot(xEnd,yEnd,'ro','MarkerSize',5,'LineWidth',1.2);
plot(xBif,yBif,'g+','MarkerSize',7,'LineWidth',1.2);

title(sprintf( ...
    'Minutiae Candidates: %d Endings, %d Bifurcations', ...
    endingsPruned,bifurcationsPruned));

legend('Ridge Ending','Bifurcation');

hold off;

%% ===================== 20. PRINT RESULTS ===========================

fprintf('\n');
fprintf('====================================================\n');
fprintf('                 FINAL RESULTS\n');
fprintf('====================================================\n');

fprintf('Image                    : %s\n',fileName);
fprintf('Image size               : %d x %d\n', ...
    size(originalGray,1),size(originalGray,2));

fprintf('Estimated ridge freq.    : %.5f cycles/pixel\n',frequency);

fprintf('ROI ratio                : %.4f\n',roiRatio);

fprintf('Mean orientation coh.    : %.4f\n',meanCoherence);

fprintf('Ridge density            : %.4f\n',ridgeDensity);

fprintf('Skeleton fragments       : %d\n',fragmentCount);

fprintf('Fragments / 10k ROI      : %.2f\n', ...
    fragmentsPer10000);

fprintf('\nRAW SKELETON\n');
fprintf('Ridge endings            : %d\n',endingsRaw);
fprintf('Bifurcations             : %d\n',bifurcationsRaw);
fprintf('Total candidates         : %d\n',rawMinutiae);

fprintf('\nAFTER SPUR PRUNING\n');
fprintf('Ridge endings            : %d\n',endingsPruned);
fprintf('Bifurcations             : %d\n',bifurcationsPruned);
fprintf('Total candidates         : %d\n',prunedMinutiae);

fprintf('====================================================\n');

%% ===================== 21. SAVE IMAGES =============================

fprintf('\nSaving output images...\n');

saveGray(originalGray, ...
    fullfile(outputFolder,'01_Acquired.png'));

saveGray(normalized, ...
    fullfile(outputFolder,'02_Normalized.png'));

saveGray(enhanced, ...
    fullfile(outputFolder,'03_Gabor_Enhanced.png'));

saveGray(denoised, ...
    fullfile(outputFolder,'04_Denoised.png'));

imwrite(uint8(255*roiMask), ...
    fullfile(outputFolder,'05_Segmented_ROI.png'));

imwrite(uint8(255*otsuBinary), ...
    fullfile(outputFolder,'06_Otsu_Binary.png'));

imwrite(uint8(255*adaptiveBinary), ...
    fullfile(outputFolder,'07_Adaptive_Binary.png'));

imwrite(uint8(255*proposedBinary), ...
    fullfile(outputFolder,'08_Proposed_Gabor_Binary.png'));

imwrite(uint8(255*skeleton), ...
    fullfile(outputFolder,'09_Skeleton.png'));

imwrite(uint8(255*prunedSkeleton), ...
    fullfile(outputFolder,'10_Pruned_Skeleton.png'));

%% ===================== 22. SAVE ORIENTATION =========================

fig = figure('Visible','off','Color','w');

imshow(normalized,[]);
hold on;

quiver(XX,YY,U,V,0.5,'r','LineWidth',0.8);

title('Fingerprint Orientation Field');

hold off;

saveas(fig,fullfile(outputFolder,'11_Orientation_Field.png'));
close(fig);

%% ===================== 23. SAVE MINUTIAE FIGURE ====================

fig = figure('Visible','off','Color','w');

imshow(prunedSkeleton);
hold on;

plot(xEnd,yEnd,'ro','MarkerSize',5,'LineWidth',1.2);
plot(xBif,yBif,'g+','MarkerSize',7,'LineWidth',1.2);

title('Detected Minutiae Candidates');
hold off;

saveas(fig,fullfile(outputFolder,'12_Minutiae.png'));
close(fig);

%% ===================== 24. SAVE TEXT REPORT =======================

reportFile = fullfile(outputFolder,'results.txt');

fid = fopen(reportFile,'w');

fprintf(fid,'FINGERPRINT IMAGE PROCESSING RESULTS\n');
fprintf(fid,'====================================\n\n');

fprintf(fid,'Image: %s\n',fileName);
fprintf(fid,'Image size: %d x %d pixels\n', ...
    size(originalGray,1),size(originalGray,2));

fprintf(fid,'Estimated ridge frequency: %.5f cycles/pixel\n',frequency);
fprintf(fid,'ROI ratio: %.4f\n',roiRatio);
fprintf(fid,'Mean orientation coherence: %.4f\n',meanCoherence);
fprintf(fid,'Ridge density: %.4f\n',ridgeDensity);
fprintf(fid,'Skeleton fragments: %d\n',fragmentCount);
fprintf(fid,'Fragments per 10000 ROI pixels: %.2f\n', ...
    fragmentsPer10000);

fprintf(fid,'\nRaw skeleton:\n');
fprintf(fid,'Ridge endings: %d\n',endingsRaw);
fprintf(fid,'Bifurcations: %d\n',bifurcationsRaw);
fprintf(fid,'Total candidates: %d\n',rawMinutiae);

fprintf(fid,'\nAfter spur pruning:\n');
fprintf(fid,'Ridge endings: %d\n',endingsPruned);
fprintf(fid,'Bifurcations: %d\n',bifurcationsPruned);
fprintf(fid,'Total candidates: %d\n',prunedMinutiae);

fclose(fid);

%% ===================== 25. FINISHED ================================

fprintf('\n====================================================\n');
fprintf('PROCESSING COMPLETED SUCCESSFULLY.\n');
fprintf('All results saved to:\n%s\n',outputFolder);
fprintf('====================================================\n');


%% ===================================================================
%                         LOCAL FUNCTIONS
% ===================================================================

function N = normalizeFingerprint(I,M0,V0)
% Mean/variance normalization.

    I = double(I);

    M = mean(I(:));
    V = var(I(:),1);

    if V < eps
        N = M0*ones(size(I));
        return;
    end

    D = sqrt(V0*(I-M).^2/V);

    N = zeros(size(I));

    above = I > M;
    below = ~above;

    N(above) = M0 + D(above);
    N(below) = M0 - D(below);
end


function [theta,coh] = orientationField(I,sigma)
% Gradient-based orientation field.

    Gx = imgradientxy(I,'sobel');
    Gy = imgradientxy(I,'sobel');

    Gxx = imgaussfilt(Gx.^2,sigma);
    Gyy = imgaussfilt(Gy.^2,sigma);
    Gxy = imgaussfilt(Gx.*Gy,sigma);

    theta = 0.5*atan2(2*Gxy,Gxx-Gyy) + pi/2;

    coh = sqrt((Gxx-Gyy).^2 + 4*Gxy.^2) ./ ...
        (Gxx+Gyy+eps);

    theta = mod(theta,pi);

    coh(~isfinite(coh)) = 0;
    coh = min(max(coh,0),1);
end


function freq = estimateFrequency(I,defaultFreq)
% Estimate ridge frequency from radial FFT spectrum.

    [H,W] = size(I);

    r1 = floor(H/4)+1;
    r2 = floor(3*H/4);

    c1 = floor(W/4)+1;
    c2 = floor(3*W/4);

    C = I(r1:r2,c1:c2);

    C = C-mean(C(:));

    wy = hann(size(C,1));
    wx = hann(size(C,2));

    C = C.*(wy*wx');

    fftSize = 256;

    F = fftshift(abs(fft2(C,fftSize,fftSize)));

    [Y,X] = ndgrid(1:fftSize,1:fftSize);

    center = floor(fftSize/2)+1;

    radius = sqrt((Y-center).^2+(X-center).^2)/fftSize;

    valid = radius > 1/20 & radius < 1/4;

    if ~any(valid(:))
        freq = defaultFreq;
        return;
    end

    bins = round(radius(valid)*fftSize);

    values = F(valid);

    maxBin = max(bins);

    profile = accumarray( ...
        bins(:),values(:), ...
        [maxBin 1],@mean,0);

    [~,peak] = max(profile);

    freq = peak/fftSize;

    if ~isfinite(freq) || freq <= 0
        freq = defaultFreq;
    end
end


function bank = createGaborBank(freq,sigma,N)
% Create a bank of zero-mean even-symmetric Gabor filters.

    half = ceil(3*sigma);

    [X,Y] = meshgrid(-half:half,-half:half);

    bank = cell(N,1);

    for k = 1:N

        theta = (k-1)*pi/N;

        Xr = -X*sin(theta)+Y*cos(theta);
        Yr =  X*cos(theta)+Y*sin(theta);

        G = exp( ...
            -(Xr.^2+Yr.^2)/(2*sigma^2)) .* ...
            cos(2*pi*freq*Xr);

        G = G-mean(G(:));

        bank{k} = G;
    end
end


function E = gaborEnhancement(I,theta,bank)
% Select the closest Gabor orientation for each pixel.

    N = numel(bank);

    responses = zeros(size(I,1),size(I,2),N);

    for k = 1:N

        responses(:,:,k) = imfilter( ...
            I,bank{k},'replicate','same');

    end

    step = pi/N;

    index = round(theta/step)+1;

    index(index>N) = 1;
    index(index<1) = 1;

    E = zeros(size(I));

    for k = 1:N

        mask = index==k;

        R = responses(:,:,k);

        E(mask) = R(mask);
    end
end


function mask = segmentFingerprint(I,block)
% Block standard deviation segmentation.

    [H,W] = size(I);

    HB = floor(H/block);
    WB = floor(W/block);

    H2 = HB*block;
    W2 = WB*block;

    cropped = I(1:H2,1:W2);

    SD = zeros(HB,WB);

    for i = 1:HB

        for j = 1:WB

            r = (i-1)*block+1:i*block;
            c = (j-1)*block+1:j*block;

            B = cropped(r,c);

            SD(i,j) = std(B(:));
        end
    end

    SD8 = uint8(255*mat2gray(SD));

    level = graythresh(SD8);

    blockMask = imbinarize(SD8,level);

    maskSmall = imresize( ...
        blockMask,[H2 W2],'nearest');

    mask = false(H,W);

    mask(1:H2,1:W2) = maskSmall;

    % Morphological closing/opening
    se = strel('disk',max(block-1,1));

    mask = imclose(mask,se);
    mask = imopen(mask,se);

    % Keep largest connected component
    CC = bwconncomp(mask,8);

    if CC.NumObjects > 1

        sizes = cellfun(@numel,CC.PixelIdxList);

        [~,idx] = max(sizes);

        newMask = false(size(mask));

        newMask(CC.PixelIdxList{idx}) = true;

        mask = newMask;
    end

    mask = imfill(mask,'holes');
end


function B = binarizeOtsu(I)
% Global Otsu thresholding.

    I8 = uint8(255*mat2gray(I));

    level = graythresh(I8);

    % Fingerprint ridges are normally darker
    B = I8 < uint8(level*255);
end


function B = binarizeAdaptive(I)
% Gaussian local adaptive threshold.

    I8 = uint8(255*mat2gray(I));

    % MATLAB adaptive threshold.
    % 'dark' means darker pixels become foreground.
    B = imbinarize(I8,'adaptive', ...
        'ForegroundPolarity','dark', ...
        'Sensitivity',0.50);
end


function B = cleanBinary(B,minObject,minHole)
% Remove small objects and fill small holes.

    B = bwareaopen(B,minObject);

    % Find holes/background components.
    background = ~B;

    CC = bwconncomp(background,8);

    for k = 1:CC.NumObjects

        pixels = CC.PixelIdxList{k};

        % Ignore components touching the image border.
        [y,x] = ind2sub(size(B),pixels);

        touchesBorder = ...
            any(y==1) || any(y==size(B,1)) || ...
            any(x==1) || any(x==size(B,2));

        if ~touchesBorder && numel(pixels) < minHole
            B(pixels) = true;
        end
    end
end


function S = pruneSpurs(S,minLength)
% Remove short branches starting from skeleton endpoints.

    changed = true;

    while changed

        changed = false;

        neighbourCount = ...
            conv2(double(S),ones(3),'same')-double(S);

        [ey,ex] = find(S & neighbourCount==1);

        for k = 1:numel(ey)

            y = ey(k);
            x = ex(k);

            if ~S(y,x)
                continue;
            end

            path = [y x];
            current = [y x];

            while size(path,1) <= minLength

                cy = current(1);
                cx = current(2);

                candidates = [];

                for dy = -1:1
                    for dx = -1:1

                        if dy==0 && dx==0
                            continue;
                        end

                        ny = cy+dy;
                        nx = cx+dx;

                        if ny>=1 && ny<=size(S,1) && ...
                           nx>=1 && nx<=size(S,2) && ...
                           S(ny,nx)

                            if ~ismember([ny nx],path,'rows')
                                candidates = [candidates;ny nx]; %#ok<AGROW>
                            end
                        end
                    end
                end

                if size(candidates,1) ~= 1
                    break;
                end

                current = candidates(1,:);

                path = [path;current]; %#ok<AGROW>
            end

            if size(path,1) <= minLength

                for p = 1:size(path,1)
                    S(path(p,1),path(p,2)) = false;
                end

                changed = true;
            end
        end
    end
end


function [endings,bifurcations] = crossingNumber(S,mask)
% Count minutiae using the Crossing Number method.

    [endingMask,bifMask] = ...
        crossingNumberMasks(S,mask);

    endings = nnz(endingMask);
    bifurcations = nnz(bifMask);
end


function [endingMask,bifMask] = crossingNumberMasks(S,mask)
% CN=1 = ridge ending
% CN=3 = bifurcation

    P = padarray(uint8(S),[1 1],0);

    P1 = P(1:end-2,1:end-2);
    P2 = P(1:end-2,2:end-1);
    P3 = P(1:end-2,3:end);
    P4 = P(2:end-1,3:end);
    P5 = P(3:end,3:end);
    P6 = P(3:end,2:end-1);
    P7 = P(3:end,1:end-2);
    P8 = P(2:end-1,1:end-2);

    CN = ( ...
        abs(double(P1)-double(P2)) + ...
        abs(double(P2)-double(P3)) + ...
        abs(double(P3)-double(P4)) + ...
        abs(double(P4)-double(P5)) + ...
        abs(double(P5)-double(P6)) + ...
        abs(double(P6)-double(P7)) + ...
        abs(double(P7)-double(P8)) + ...
        abs(double(P8)-double(P1)) )/2;

    endingMask = S & CN==1;
    bifMask = S & CN==3;

    % Ignore minutiae close to ROI border.
    borderSafeMask = imerode(mask,ones(15));

    endingMask = endingMask & borderSafeMask;
    bifMask = bifMask & borderSafeMask;
end


function saveGray(I,fileName)
% Save a floating-point image safely as an 8-bit PNG.

    I8 = uint8(255*mat2gray(I));

    imwrite(I8,fileName);
end
