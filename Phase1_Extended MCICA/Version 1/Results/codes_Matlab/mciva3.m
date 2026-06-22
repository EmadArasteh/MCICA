function [final_out_fmri, LS_fMRI, metrics] =  mciva3(URfmri_data,info,URbrmask,varargin)
% build default options structure
opts = struct( ...
    'interp', 'cubic', ... % interpolation: linear, (cubic)
    'FracRef', 0.1, ... % fraction of timepoints that are used for reference volumes
    'NoComps', 35, ... % number of ICA components
    'NoBasis', 50, ... % number of basis volumes at each time step
    'verbose', true, ... % verbose true enables print statements
    'ExtraRange',0.1, ... % how much beyond the range of estimated movements we should generate basis volumes
    'NoIter', 1, ...       % number of iterations
    'Nesting', 4, ...     % how many instances in each of 6 dimensions to sample for original basis volumes
    'RefIter',1, ...     % number of iterations for Reference volume
    'RefDecay', 0.5, ...  % how much to reduce transformation parameters
    'MinRange', 0.05,... % minimum range for transformation parameters
    'KeepIter', false, ...  % whether to keep interated versions of data
    'UseMahal', true, ... % whether or not to use Mahalanobis distance
    'ComputeMI', false, ...   % compute MI at each iteration
    'ComputeDiff', false, ...  % compute temporal differences at each iteration
    'ComputeNeighCorr',false, ....  % compute mean correlation between each voxel and immediate neighbours at each iteration
    'CompareToMean', true ....   % compare to either 'first' or mean image for original motion correction
    );

% load in user supplied options
opts=getopt(opts,varargin{:});
if ~ isequal(size(URfmri_data(:,:,:,1)),size(URbrmask))
    error('brain mask and fMRI volumes have to be same size')
end
tstart = tic;
%% masks for original full volumes
URdata_size = size(URfmri_data);  % e.g, 80 80 36 240
URvolume_size = URdata_size(1:3);   % size of the brain of a single timepoint
num_timepoints = URdata_size(4);       % number of timepoints
URfmri_data = double(URfmri_data);   % in case int16
num_refs = round(opts.FracRef*num_timepoints);
% world coordinates for original-size volume
RA = getRA(URvolume_size,info,URbrmask);

%% first compute Least Squares estimate on whole volume to be within 1 voxel using  matlab function imregtform
if opts.verbose, fprintf('\nComputing crude estimates ....'); end
% update mask to make sure don't get zero voxels after LS motion correction
[LS_fMRI, CrudeEstimates,UnCropped_brmask] = LS_estimate(URfmri_data, RA, URbrmask,opts);
metrics.MovEst = CrudeEstimates;   % pack metrics result
metrics.NewMask = UnCropped_brmask;
%% get masks compute metrics on original data
%%cropping to subvolumes for speed
% could likely take min/max in each direction then increase/decrease by 1.
% However, for now find indices (Iadj) of all voxels that neighbour each voxel in
% UnCropped_brmask to create UnCropped_halo_brmask, then find min/max of
% those voxel positions
[Iadj, URhalo_ptr, subvol_range, brmask_ptr, halo_ptr, Nx,Ny,Nz] = getMasks(UnCropped_brmask, URvolume_size);

% calculate metrics on original data with updated mask to allow for direct comparison
metrics.Orig = computeMetrics(URfmri_data,UnCropped_brmask, Iadj, opts);
if opts.verbose, fprintf('done.'); end

metrics.CropRange = subvol_range;
vol = LS_fMRI(:,:,:,1);
Nv = subvolume(vol,subvol_range);
croppedSize = size(Nv);
% crop input data to subvolume
current_cropped_fmri_data = zeros(croppedSize(1),croppedSize(2),croppedSize(3),num_timepoints);
for i = 1:num_timepoints
    vol = LS_fMRI(:,:,:,i);
    Nv = subvolume(vol,subvol_range);
    current_cropped_fmri_data(:,:,:,i) = Nv;
end
% specify brmask in cropped space
brmask = zeros(croppedSize);
brmask(brmask_ptr) = true;
halo_brmask = zeros(croppedSize);
halo_brmask(halo_ptr) = true;
brmask = logical(brmask);
halo_brmask = logical(halo_brmask);

% % "pith" allows us to find voxels in halo_brmask that correspond to brmask
[~,pith,~] = intersect(halo_ptr,brmask_ptr);
% world coordinates for subvolume
maskRA = getRA(croppedSize,info,brmask);


% since this is before iteration with McIVA, capture LS metrices in cropped
% space to allow for direct comparison of McIVA
metrics.LS = computeMetrics(current_cropped_fmri_data,brmask, Iadj, opts);



%% main outer loop
for outer = 1:opts.NoIter
    if opts.CompareToMean
        fixedVolume =  mean(current_cropped_fmri_data,4);   % use mean image or first image?
    else
        fixedVolume =  current_cropped_fmri_data(:,:,:,1);
    end
    % for first iteration, use LS estimates, after that use smaller values specified in opts
    transParms = get_transParms(outer,CrudeEstimates,opts);
    if opts.verbose, fprintf('\nComputing ICs of movement ....'); end
    [MnSubspace, ~, itformMats]  =   span_subspace3(fixedVolume, halo_brmask, maskRA, 0, transParms, opts);
    MnSubspace = MnSubspace(pith,:);  % only look at brmask voxels for ICA
    %  Find ICs of differences between mean_image and mean_image after arbitrary transformations
    fixedVolume =  mean(current_cropped_fmri_data,4);
    mnImage = fixedVolume(brmask);
    Motions = (MnSubspace' - repmat(mnImage',size(MnSubspace,2) ,1));
    C = fastica (Motions,'lastEig',opts.NoComps,'verbose','off');
    pC = pinv(C);
    
    volDiffs = zeros(num_timepoints, nnz(brmask));
    for i = 1: num_timepoints
        thisVol = current_cropped_fmri_data(:,:,:,i);
        volDiffs(i,:) = thisVol(brmask) - mnImage;
    end
    
    ProjMnOnIC = Motions*pC; % find projection of (T(mean_volume) - mean_volume) on ICs.
    % Choose reference timepoints by points that have least projection on
    % movement ICs
    ProjVolsOnICs = volDiffs*pC ;  % find projection of each time point (vol_i - mean_volume) on the ICs in original data
    
    if opts.UseMahal
        d = mahal(ProjVolsOnICs, ProjMnOnIC);  
    else
        d =  sum(abs(ProjVolsOnICs),2);
    end   
    [~,ind] = sort(d, 'ascend');
    reference_timepoints = ind(1:num_refs);
    remaining_timepoints = setxor(1:num_timepoints, reference_timepoints);
    for i = 1:num_timepoints
        if opts.UseMahal
        d = mahal(repmat(ProjVolsOnICs(i,:),size(ProjMnOnIC,1),1) - ProjMnOnIC, ProjMnOnIC);
        else
            d = sums(abs(repmat(ProjVolsOnICs(i,:),size(ProjMnOnIC,1),1) - ProjMnOnIC),2);
        end
        [~,ind] = sort(d, 'ascend');
        iMatIndex(i,:) = ind(1:opts.NoBasis);   % these will the the indices for the basis volumes for the ith time point.
    end
    % iMatIndex is the indices (at each time point), which have the least  projection  the shifted mean Volume
    %  then use the *inverse* transformation of these shifted volumes
    if opts.verbose, fprintf('done.\nCorrecting reference volumes to themselves ....'); end
    ref_vols = current_cropped_fmri_data(:,:,:,reference_timepoints);
    remaining_cropped_data = current_cropped_fmri_data(:,:,:,remaining_timepoints);
    %% correct the reference volumes to themselves using one another
    % don't think we can parallelize this because we are correcting to each
    % other
    for RI = 1: opts.RefIter   % in case we want to iterate on Ref volumes first
        scaling = opts.RefDecay^(RI-1);  % this will just be 1 for first iteration
        f1 = waitbar(0,'Correcting Reference Volumes to each other ...');
        for i = 1:num_refs
            remaining_ref_vols = setxor(i,1:num_refs);  % correct current ref volume to all other ref volumes
            this_vol = ref_vols(:,:,:,i);
            these_itforms =  itformMats(iMatIndex(reference_timepoints(i),:));
            for k = 1:length(these_itforms)
                these_itforms{k}.T = (these_itforms{k}.T - eye(4))*scaling + eye(4);  % reduce offdiagonals of itrans matrices by scaling for each iteration.
            end
            [CurrVolsubspace]  =   span_subspace3(this_vol, halo_brmask, maskRA, num_refs-1,these_itforms, opts);
            rf = zeros(num_refs-1,nnz(brmask));
            for j = 1:num_refs-1   % possible to vectorize ?
                tmp = ref_vols(:,:,:,remaining_ref_vols(j));
                rf(j,:) = tmp(brmask)' - mean(tmp(brmask));
            end
            % will need to allow opts to choose other IVA approaches
            [Weights_IVA,~,~] = iva_second_order({CurrVolsubspace(pith,:)', rf},'jdiag_initW',true);  % train weights on brmask
            corr_temp = Weights_IVA{1}*CurrVolsubspace';
            % in order to deal with degeneracy of sign, determine mean and scaling
            % to best match data after crude motion correction
            Y = this_vol(halo_brmask);
            X = corr_temp(1,:)';
            B = robustfit(X(pith),Y(pith));
            yhat = [ones(size(Y)), X]*B;
            this_vol(brmask) = yhat(pith);   %current just looking brmask voxels, not halo_brmask voxels
            ref_vols(:,:,:,i) = this_vol;
            waitbar(i/num_refs,f1);
        end
        close(f1);
    end
    %% correct remaining volumes
    if opts.verbose, fprintf('done.\nCorrecting remaining volumes ....'); end
    % Correct rest of volumes to now-corrected reference volumese
    rf = zeros(num_refs,nnz(brmask));
    for j = 1:num_refs   % possible to vectorize ?
        tmp = ref_vols(:,:,:,j);
        rf(j,:) = tmp(brmask)' - mean(tmp(brmask));
    end
    parfor i = 1:length(remaining_timepoints)
        this_vol =  remaining_cropped_data(:,:,:,i);
        thisPt = remaining_timepoints(i);
        [CurrVolsubspace]  =   span_subspace3(this_vol, halo_brmask, maskRA, num_refs, itformMats(iMatIndex(thisPt,:)), opts);
        [Weights_IVA,~,~] = iva_second_order({CurrVolsubspace(pith,:)', rf},'jdiag_initW',true);
        corr_temp = Weights_IVA{1}*CurrVolsubspace';  % ICA computed on means removed
        Y = this_vol(halo_brmask);
        X = corr_temp(1,:)';
        B = robustfit(X(pith),Y(pith));
        yhat = [ones(size(Y)), X]*B;
        this_vol(brmask) = yhat(pith);
        remaining_cropped_data(:,:,:,i) = this_vol;
    end
    % update current_cropped_fmri_data with ref_volumes and remaining_cropped_data
    current_cropped_fmri_data(:,:,:,reference_timepoints) = ref_vols;
    current_cropped_fmri_data(:,:,:,remaining_timepoints) = remaining_cropped_data;
    % expand data to original (non-cropped) size for output
    original_size_out_fmri = reExpand(URfmri_data,current_cropped_fmri_data,Nx,Ny,Nz);
    %% copy output variables and/or continue iterations
    met = computeMetrics(current_cropped_fmri_data,brmask, Iadj, opts);
    if opts.NoIter > 1
        metrics.McIVA{outer} = met;
        if opts.KeepIter % determine if outputs are cell arrays or variables
            final_out_fmri{outer} =  original_size_out_fmri;
        else
            final_out_fmri =  original_size_out_fmri;
        end
    else
        metrics.McIVA = met;
        final_out_fmri =  original_size_out_fmri;
    end
    if opts.verbose, fprintf('done.'); end
end  % outer
if opts.verbose, fprintf('\nElapsed time: %s secs.\n', num2str(toc(tstart))); end
end
%% get_transParms
function transParms = get_transParms(outer,CrudeEstimates,opts)
if outer ==1
    RCE = range(CrudeEstimates);
    mCE = min(CrudeEstimates); mCE(mCE > -opts.MinRange) = -opts.MinRange;
    mxCE = max(CrudeEstimates); mxCE(mxCE < opts.MinRange) = opts.MinRange;
    % choose basis volumes spanning ranges based on crude estimates
    transParms = cell(6,1);
    for i = 1:6
        transParms{i} = linspace(mCE(i)-opts.ExtraRange*RCE(i), mxCE(i)+opts.ExtraRange*RCE(i),opts.Nesting);
    end
else
    transParms = {linspace(-opts.ExtraRange,opts.ExtraRange,opts.Nesting)};
    for i =1:5
        transParms{end+1} = linspace(-opts.ExtraRange,opts.ExtraRange,opts.Nesting);
    end
end
end
%% getMasks
function [out, URhalo_ptr, subvol_range, brmask_ptr, halo_ptr, Nx,Ny,Nz] = getMasks(URbrmask, URvol_size)
% given the brain mask, ptr, find voxels in ptr that are neighours
%
% for i = 1:num_timepoints
%     vol = fmri(:,:,:,i);
%     data(i,:) = vol(brmask);
% end
% which indices are neighours to voxels?   i.e. find matrix out so that:
%  vec = out(j,:);
% data_of_neighbours_to_voxel_j = data(:,vec(~isnan(vec)));
% 
URbrmask_ptr = find(URbrmask);
[x,y,z] = ind2sub(URvol_size,URbrmask_ptr);
Iadj = NaN(nnz(URbrmask),27);
c = 0;
for dx = -1:1
    curx = x + dx;
    for dy = -1:1
        cury = y + dy;
        for dz = -1:1
            curz = z + dz;
            c = c + 1;
            valid = curx > 0 & curx <=URvol_size(1) & cury > 0 & cury <=URvol_size(2) & curz > 0 & curz <= URvol_size(3);
            Iadj(valid,c) = sub2ind(URvol_size,curx(valid),cury(valid),curz(valid));
        end
    end
end
Iadj(:,14) = [];   %this is with itself

%Iadj is in original space, now want reference to pointer space
% convert to vec for speed
Iadj = Iadj(:);
URhalo_ptr = unique(Iadj(~isnan(Iadj)));
[Lia,Locb] = ismember(Iadj, URbrmask_ptr);
out = NaN(size(Iadj));
out(Lia) = Locb(Locb ~= 0);
out = reshape(out,[],26);


[xmask,ymask,zmask] = ind2sub(URvol_size,URhalo_ptr);
subvol_range = [min(ymask) max(ymask) min(xmask) max(xmask) min(zmask) max(zmask)];  % find min/max of halo voxels
% specify brmask in cropped space
vol = zeros(URvol_size);
vol(URbrmask_ptr) = true; %1:length(URbrmask_ptr);
[Nx,Ny,Nz,Nv] = subvolume(vol,subvol_range);
brmask_ptr = find(Nv);

vol = zeros(URvol_size);
vol(URhalo_ptr) = true; % 1:length(URhalo_ptr);
halo_ptr = find(subvolume(vol,subvol_range));

end

%% reExpand
function outData = reExpand(URdata,inData,Nx,Ny,Nz)  % re-expands cropped volumes to original size
outData = URdata;
num_timepoints = size(outData,4);
for j = 1:num_timepoints
    vol =  URdata(:,:,:,j);
    vol(sub2ind(size(vol),Ny,Nx,Nz)) = inData(:,:,:,j);  % note swap of X and Y
    outData(:,:,:,j) = vol;
end

end
%% Compute Metrics
function met = computeMetrics(fmri,brmask, Iadj, opts)   %  take 4 dimenstional data and compute metrics
sz = size(fmri); vol_size = sz(1:3); num_timepoints = sz(4);
vals = zeros(num_timepoints, nnz(brmask));
for i = 1: num_timepoints
    vol = fmri(:,:,:,i);
    vals(i,:) = vol(brmask)';
end
met.std = std(vals);
met.mn = mean(vals);

if opts.ComputeMI
    met.MI = mutualI(vals(1,:), vals(2:end,:));
end
if  opts.ComputeDiff
    met.tdiff = sum(abs(diff(vals)),2);
end

if opts.ComputeNeighCorr
    for i = 1:nnz(brmask)  % loop over all voxels
        its_neighbours = Iadj(i,:);
        its_neighbours(isnan(its_neighbours)) = [];
        if ~isempty(its_neighbours)
            C = corrcoef(vals(:,[i,its_neighbours]));
            met.NeighCorr(i) = mean(abs(C(1,2:end)));
        else
            met.NeighCorr(i) = 0;
        end
    end
end
met.CarpetPlot = 100*detrend(vals)./repmat(mean(vals),size(vals,1),1); 
end
%% get LS estimates
function [CrudeEst_fMRI,CrudeEstimates, newbrmask] = LS_estimate(fmri_data, RA,brmask,opts)
[optimizer,metric] = imregconfig('monomodal');
num_timepoints = size(fmri_data,4);
CrudeMat = zeros(4,4,num_timepoints);
CrudeEst_fMRI = fmri_data;  % copy over original data for outside of brain voxels
if opts.CompareToMean
    fixedVolume =  mean(fmri_data,4);   % use mean image or first image?
else
    fixedVolume =  fmri_data(:,:,:,1);   %
end
% collect voxels that are zero after LS fit to remove from brain mask
for i = 1:num_timepoints
    movingVolume = fmri_data(:,:,:,i);
    geomtform = imregtform(movingVolume, RA, fixedVolume, RA, 'rigid', optimizer, metric);
    CrudeMat(:,:,i) = geomtform.T;
    transVol = imwarp(movingVolume, RA, affine3d(geomtform.T), 'OutputView',RA,'FillValue',0,'interp',opts.interp);
    zeroVoxels{i} = find(transVol == 0 & movingVolume ~= 0)';
    movingVolume(brmask) = transVol(brmask);
    CrudeEst_fMRI(:,:,:,i) = movingVolume;
end
AllZeroVoxels = [];
for i = 1:num_timepoints
    AllZeroVoxels = [AllZeroVoxels,zeroVoxels{i}];
end

brmask_ptr = find(brmask);
[~,ia,~] = intersect(brmask_ptr,unique(AllZeroVoxels));
newbrmask_ptr = brmask_ptr;
newbrmask_ptr(ia) = [];

newbrmask = zeros(size(transVol),'logical');
newbrmask(newbrmask_ptr) = true;

for i = 1:num_timepoints
    vol1= fmri_data(:,:,:,i);   % original data
    vol2 = CrudeEst_fMRI(:,:,:,i); % contains unwanted zeros
    vol1(newbrmask) = vol2(newbrmask);
    CrudeEst_fMRI(:,:,:,i) = vol1;
end


% save crude motion estimates
for i = 1:num_timepoints
    M = CrudeMat(:,:,i);
    EulerAngles.X  = atan2(M(3,2), M(3,3))* (180.0/pi);
    EulerAngles.Y   = atan2(-M(3,1), sqrt(M(3,2)*M(3,2) + M(3,3))) * (180.0/pi);
    EulerAngles.Z = atan2(M(2,1),M(1,1)) * (180.0/pi);
    Translations.X = M(4,1);
    Translations.Y = M(4,2);
    Translations.Z = M(4,3);
    CrudeEstimates(i,:) = [Translations.X,  Translations.Y,  Translations.Z, EulerAngles.X, EulerAngles.Y, EulerAngles.Z];
end
end
function RA = getRA(volume_size,info,brmask)  % establish imref3d variable
% computer Centre of Mass for Brain mask. Can't use get_center_and_axes2
% since that now uses imref3d object to use "World" co-ordinates instead of voxels
[mesh_x, mesh_y, mesh_z] = meshgrid(1:volume_size(1),1:volume_size(2),1:volume_size(3));
br = double(brmask);
mass = sum(br(:)); comx = sum(br(:).*mesh_x(:))/mass; comy = sum(br(:).*mesh_y(:))/mass; comz = sum(br(:).*mesh_z(:))/mass;
ref_ctr = [comx; comy; comz];

% make centre of mask as centre of subsequent volumes.
% don't swap X and Y as we are not visualizing
RA = imref3d(volume_size,info.PixelDimensions(1),info.PixelDimensions(2),info.PixelDimensions(3));

% The "world limits"  provided in the 2nd and 3rd arguments to imref2d measure from the outside of the pixels, not the centers.
% https://www.mathworks.com/matlabcentral/answers/593431-imref2d-or-3d-show-wrong-resolution#answer_501679
RA.XWorldLimits = ([0 volume_size(1)] - (ref_ctr(1)-0.5)) *info.PixelDimensions(1);
RA.YWorldLimits = ([0 volume_size(2)] - (ref_ctr(2)-0.5)) *info.PixelDimensions(2);
RA.ZWorldLimits = ([0 volume_size(3)] - (ref_ctr(3)-0.5)) *info.PixelDimensions(3);
% sameAsInput = affineOutputView(volume_size,tform,'BoundsStyle','SameAsInput');
end

function properties = getopt(properties,varargin)
%GETOPT - Process paired optional arguments as 'prop1',val1,'prop2',val2,...
%
%   getopt(properties,varargin) returns a modified properties structure,
%   given an initial properties structure, and a list of paired arguments.
%   Each argumnet pair should be of the form property_name,val where
%   property_name is the name of one of the field in properties, and val is
%   the value to be assigned to that structure field.
%
%   No validation of the values is performed.
%%
% EXAMPLE:
%   properties = struct('zoom',1.0,'aspect',1.0,'gamma',1.0,'file',[],'bg',[]);
%   properties = getopt(properties,'aspect',0.76,'file','mydata.dat')
% would return:
%   properties =
%         zoom: 1
%       aspect: 0.7600
%        gamma: 1
%         file: 'mydata.dat'
%           bg: []
%
% Typical usage in a function:
%   properties = getopt(properties,varargin{:})

% Function from
% http://mathforum.org/epigone/comp.soft-sys.matlab/sloasmirsmon/bp0ndp$crq5@cui1.lmms.lmco.com

% dgleich
% 2003-11-19
% Added ability to pass a cell array of properties

if ~isempty(varargin) && (iscell(varargin{1}))
    varargin = varargin{1};
end

% Process the properties (optional input arguments)
prop_names = fieldnames(properties);
TargetField = [];
for ii=1:length(varargin)
    arg = varargin{ii};
    if isempty(TargetField)
        if ~ischar(arg)
            error('Property names must be character strings');
        end
        %f = find(strcmp(prop_names, arg));
        if isempty(find(strcmp(prop_names, arg),1)) %length(f) == 0
            error('%s ',['invalid property ''',arg,'''; must be one of:'],prop_names{:});
        end
        TargetField = arg;
    else
        properties.(TargetField) = arg;
        TargetField = '';
    end
end
if ~isempty(TargetField)
    error('Property names and values must be specified in pairs.');
end

end


%
%  Mutual
%
%  function to calculate the mutual information
%			between ref, and all rows in xin
%	 assumes ref & xin are of same length
%
%  mi = mutual(ref, xin, [nbins]);
%
%	default: nbins = 20;
%
%  Martin McKeown, Duke University, 1998
%	martin.mckeown@duke.edu
%

function mi = mutualI(ref,xin)
% first convert to z-scores to reduce outliers
% ref = (ref-mean(ref))/std(ref);
% for i = 1:size(xin,1)
%     xin(i,:) = (xin(i,:)-mean(xin(i,:)))/std(xin(i,:));
% end
% alpha = 0.4;
% % push through nonlinearity:
%
% xin = 3 * tanh(alpha*xin);
% ref = 3 * tanh(alpha*ref);
%
eps = 1e-15;
ref = ref(:)';
notests = size(xin,1);
X = ref;
optNx = max(10,sshist(ref));
optNy = max(10,sshist(xin(1,:)));
[~,c] = hist3([ref(:), xin(1,:)'],'Nbins',[optNx, optNy]);
for i = 1:notests
    Y = xin(i,:);
    
    joint = hist3([X(:),Y(:)],'Ctrs',c);
    if i == 1
        refvals = sum(joint)/sum(sum(joint));
        refent = -sum(refvals.*log(refvals+eps));
    end
    
    %
    % joint is now a contingency table
    %
    % calculate entropy of xin(i,:)
    xp = sum(joint')/sum(sum(joint));
    xent = -sum(xp.*log(xp+eps));
    % calculate total entropy
    totp = joint(:)./sum(sum(joint));
    totent = -sum(totp.*log(totp+eps));
    mi(i) = 2*(xent+refent-totent)/(xent+refent+eps);
end
end




function [optN, C, N] = sshist(x,N)
% [optN, C, N] = sshist(x,N)
%
% Function `sshist' returns optimal number of bins in a histogram
% used for density estimation.
% Optimization principle is to minimize expected L2 loss function between
% the histogram and an unknown underlying density function.
% An assumption made is merely that samples are drawn from the density
% independently each other.
%
% The optimal binwidth D* is obtained as a minimizer of the formula,
% (2K-V) / D^2,
% where K and V are mean and variance of sample counts across bins with width D.
% Optimal number of bins is given as (max(x) - min(x)) / D*.
%
% Original paper:
% Shimazaki and Shinomoto, A method for selecting the bin size of a time histogram
% Neural Computation 19(6), 1503-1527, 2007
% http://dx.doi.org/10.1162/neco.2007.19.6.1503
%
% Example usage:
% optN = sshist(x); hist(x,optN);
%
% Input argument
% x:    Sample data vector.
% N (optinal):
%       A vector that specifies the number of bins to be examined.
%       The optimal number of bins is selected from the elements of N.
%       Default value is N = 2:50.
%       * Do not search binwidths smaller than a sampling resolution of data.
%
% Output argument
% optN: Optimal number of bins.
% N:    Bin numbers examined.
% C:    Cost function of N.
%
% See also SSKERNEL
%
% Copyright (c) 2009, Hideaki Shimazaki All rights reserved.
% http://2000.jukuin.keio.ac.jp/shimazaki

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Parameters Setting
x = reshape(x,1,numel(x));
x_min = min(x);
x_max = max(x);

if nargin < 2
    buf = abs(diff(sort(x)));
    dx = min(buf(logical(buf ~= 0)));
    N_MIN = 2;              % Minimum number of bins (integer)
    % N_MIN must be more than 1 (N_MIN > 1).
    N_MAX = min(floor((x_max - x_min)/(2*dx)),50);
    % Maximum number of bins (integer)
    N = N_MIN:N_MAX;        % # of Bins
end

SN = 30;                    % # of partitioning positions for shift average
D = (x_max - x_min) ./ N;   % Bin Size Vector

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Computation of the Cost Function
Cs = zeros(length(N),SN);
for i = 1: length(N)
    
    shift = linspace(0,D(i),SN);
    for p = 1 : SN
        edges = linspace(x_min+shift(p)-D(i)/2,...
            x_max+shift(p)-D(i)/2,N(i)+1);   % Bin edges
        
        ki = histc(x,edges);               % Count # of events in bins
        ki = ki(1:end-1);
        
        k = mean(ki);                      % Mean of event count
        v = sum( (ki-k).^2 )/N(i);         % Variance of event count
        
        Cs(i,p) = ( 2*k - v ) / D(i)^2;    % The Cost Function
    end
    
end
C = mean(Cs,2);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Optimal Bin Size Selectioin
[Cmin idx] = min(C);
optN = N(idx);                         % Optimal number of bins
%optD = D(idx);                         % *Optimal binwidth
%edges = linspace(x_min,x_max,N(idx));  % Optimal segmentation
end
function [subspace, tformMats, itformMats]  =  span_subspace3(CV, halo_brmask, RA, noComps, transParms, opts)

%
%[subspace, tformMats, itformMats]   =  span_subspace2(current_volume, halo_brmask, RA, noComps, transParms, opts)
%
%
% now changed. transParms can either be a cell array, or a matrix with 6
% columns, with each row representating a specific transformation of Rotx
% Roty, Rotz, Transx, Transy, Transz.
% if a cell array, it can express ranges of each movement parameters: transParms = {-1:0.1:1, -0.2:0.1:0.2 ...}
% OR it can be a cell array of affine3d objects
%

% now returns subspace_trans, a matrix with 6 columns, with each row
% representing the transformation of a different volume

% returns tformMats and itformMats

%
% if noComps = 0, then no PCA is performed
%
TransMatsGiven = false;
if iscell(transParms)
    if  isa(transParms{1},'affine3d')
        NumTrans = length(transParms);
        TransMatsGiven = true;
    else
        
        NumTrans =  prod(cellfun(@length,transParms));  % total number of transformations
        [rotX,rotY,rotZ,shftX,shftY,shftZ] = ndgrid(transParms{:});   % getting all rotations and shifts for a given iteration
        rotX = rotX(:); rotY = rotY(:); rotZ = rotZ(:); shftX = shftX(:); shftY = shftY(:); shftZ = shftZ(:);
    end
else
    NumTrans = size(transParms,1);
    rotX = transParms(:,1); rotY = transParms(:,2); rotZ = transParms(:,3); shftX = transParms(:,4); shftY = transParms(:,5); shftZ = transParms(:,6);
end

All_transformed_images = zeros(NumTrans, numel(CV));


for idx = 1:NumTrans
    if TransMatsGiven
        tformMats{idx} = transParms{idx};
    else
        [xR,yR,zR]=deal(rotX(idx)*pi/180,rotY(idx)*pi/180,rotZ(idx)*pi/180);
        URroll = [1 0 0; 0 cos(xR) -sin(xR); 0 sin(xR) cos(xR)]; roll = eye(4); roll(1:3,1:3) = URroll;
        URpitch = [cos(yR) 0 sin(yR); 0 1 0 ; -sin(yR) 0 cos(yR)];  pitch = eye(4); pitch(1:3,1:3) = URpitch;
        URyaw = [cos(zR) -sin(zR) 0; sin(zR) cos(zR) 0; 0 0 1]; yaw = eye(4); yaw(1:3,1:3) = URyaw;
        shiftMat = eye(4); shiftMat(4,1:3) = [shftX(idx), shftY(idx), shftZ(idx)];
        tformMats{idx} = affine3d(shiftMat * yaw * pitch * roll);  % this does NOT commute:   going from inverse transformation, centring, roll, pitching, yaw, uncentering and shifting
    end
    itformMats{idx} = invert(tformMats{idx});
end

parfor idx = 1:NumTrans
    transVol = imwarp(CV, RA, tformMats{idx}, 'OutputView',RA,'FillValue',0,'interp', opts.interp);
    All_transformed_images(idx, :) = transVol(:)';
end

if noComps ~= 0
    [U,~,~] = svd(All_transformed_images(:, halo_brmask)',0);
    subspace = U(:,1:noComps);
else
    subspace = All_transformed_images(:,halo_brmask)';
end
end
