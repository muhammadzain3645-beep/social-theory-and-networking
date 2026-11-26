function [csi,mcc] = csi_mcc(T,O)

m=confusionmat(T,O);
tn=m(1,1);
tp=m(2,2);
fn=m(2,1);
fp=m(1,2);

mcc=(tp*tn-fp*fn)/sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));
ppv=tp/(tp+fp);
tpr=tp/(tp+fn);
csi=ppv+tpr-1;


end

