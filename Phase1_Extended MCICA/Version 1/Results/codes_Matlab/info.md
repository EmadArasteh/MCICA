[9:24 AM]Also, @Ailar to save you some time, here is some code snippet and some data (courtesy of @Soojin Lee) with brain mask:
infile = ‘PDBALSIM_V11_WIP_RS_fMRI_240DYN_SENSE_3_1.nii.gz’;
maskfile = ‘V11_struct_in_func_bet_mask.nii.gz’;

fmri_image = niftiread(fullfile(inpath,infile));
fmri_image = single(fmri_image);
info = niftiinfo(fullfile(inpath,infile));
URbrmask = niftiread(fullfile(inpath,maskfile));
brmask = logical(imresize3(URbrmask,size(squeeze(fmri_image(:,:,:,1))),‘Nearest’));I think FIRST we should examine the cost function.  The following code first uses a LS algorithm to crudely detect volumes with the least motion to act as reference volumes.   Then I think we should take n references volumes, R, then see how the proposed metric varies when computed on [R;corrupted(i,:)]   where corrupted(i,:) is a volume purposely corrupted by more and more motion