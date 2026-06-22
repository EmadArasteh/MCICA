newmask = metrics5.NewMask;
num_times = size(out_fmri_image,4);
data = zeros(num_times,nnz(newmask));


for i = 1:num_times
    vol = LS_fMRI(:,:,:,i);
    data(i,:) = vol(newmask)';
end
LLS = fMRI_metric(data);

for i = 1:num_times
    vol = fmri_image(:,:,:,i);
    data(i,:) = vol(newmask)';
end
LRaw = fMRI_metric(data);


for j = 1:10    
    for i = 1:num_times
        vol = out_fmri_image{j}(:,:,:,i);
        data(i,:) = vol(newmask)';
    end
    LIVA(j) = fMRI_metric(data);
end



x = [LRaw, LLS, LIVA];
bar(x - min(x))
