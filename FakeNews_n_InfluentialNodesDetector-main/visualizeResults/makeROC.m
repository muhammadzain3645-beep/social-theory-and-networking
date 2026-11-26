function auc=makeROC(T,O,par)

[tpr,fpr]=roc(T,O);
dim1=[];
dim2=[];
for i=1:numel(fpr)
    dim1=[dim1 fpr{i}]; %#ok<*AGROW>
    dim2=[dim2 tpr{i}];
end

A=[sort(dim1,'ascend') 1];
B=[sort(dim2,'ascend') 1];

auc=trapz(A,B);
plot(A,B,par,'linewidth',2);
%hold on
%plot([0 1],[0 1])
xlabel('FPR');
ylabel('TPR');
axis square;
grid on
title('ROC')
axis([0 1 0 1])

end