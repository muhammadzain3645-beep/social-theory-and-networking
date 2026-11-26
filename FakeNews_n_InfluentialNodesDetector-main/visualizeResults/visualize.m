function visualize(out1,out2,out3,out4,real)

lbl={'Real','Rumor'};
names={'Proposed','Random Forest','SVM','KNN'};
CL=length(lbl);

[Acc(1), precision(1), recall(1), Fscore(1), pr(1).d, rc(1).d, f1(1).d]=sens_spec(real(:),out1(:));
[Acc(2), precision(2), recall(2), Fscore(2), pr(2).d, rc(2).d, f1(2).d]=sens_spec(real(:),out2(:));
[Acc(3), precision(3), recall(3), Fscore(3), pr(3).d, rc(3).d, f1(3).d]=sens_spec(real(:),out3(:));
[Acc(4), precision(4), recall(4), Fscore(4), pr(4).d, rc(4).d, f1(4).d]=sens_spec(real(:),out4(:));


% accuracy bar
figure;
bar(Acc)
set(gca,'xTick',0:5)
set(gca,'xTickLabelRotation',-30,'xTickLabel',{' ','Proposed','Random Forest','SVM','KNN',' '})
ylabel('Average Accuracy (%)');

axis([0.5 4.5  0 100 ]);
ylim([0 100])
grid on

% performance parameters
tab=[precision; recall; Fscore];
figure;
bar(tab')
set(gca,'xTick',0:5)
set(gca,'xTickLabelRotation',-30,'xTickLabel',{' ','Proposed','Random Forest','SVM','KNN',' '})
legend({'Precision','Recall','F-Measure'},'orientation','horizontal','location','northoutside')
axis([0.5 4.5 0 1  ]);
ylabel('Classification Quality');

grid on

[csi(1), mcc(1)]=csi_mcc(real(:),out1(:));
[csi(2), mcc(2)]=csi_mcc(real(:),out2(:));
[csi(3), mcc(3)]=csi_mcc(real(:),out3(:));
[csi(4), mcc(4)]=csi_mcc(real(:),out4(:));

mark={'ro-','mv:','db--','ks-.'};

figure;
subplot 221, plotConfMat(makemat(real(:)',out1(:)'),lbl,names{1});
subplot 222, plotConfMat(makemat(real(:)',out2(:)'),lbl,names{2});
subplot 223, plotConfMat(makemat(real(:)',out3(:)'),lbl,names{3});
subplot 224, plotConfMat(makemat(real(:)',out4(:)'),lbl,names{4});


figure
auc(1)=makeROC(ind2vec(real(:)',CL),ind2vec(out1(:)',CL),'r-');
hold on
auc(2)=makeROC(ind2vec(real(:)',CL),ind2vec(out2(:)',CL),'m:');
auc(3)=makeROC(ind2vec(real(:)',CL),ind2vec(out3(:)',CL),'b--');
auc(4)=makeROC(ind2vec(real(:)',CL),ind2vec(out4(:)',CL),'k-.');

grid on
for i=1:numel(names)
    lnames{i}=sprintf('%s, [AUC=%1.4f]',names{i},auc(i));
end
legend(lnames,'location','best')


figure
bar3([mcc; csi; auc]');
set(gca,'xTickLabelRotation',-25,'xTickLabel',{'MCC','CSI','AUC'})
set(gca,'yTickLabelRotation',38,'yTickLabel',names)
zlabel('Value')
zlim([.2 1])
grid on
colormap lines
view(-66,24)


% summary table
result=[tab; Acc; mcc; csi; auc]';
ff=figure('position',[100 100 880 400]);
H=uitable('parent',ff,'RowName',names,...
    'ColumnName',{'Precision','Recall','F-Measure','Accuracy(%)','MCC','CSI','AUC'},...
    'position',[10 10 860 380]);
set(H,'data',result)

