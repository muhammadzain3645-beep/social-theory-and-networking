function [Acc, prec, rec, f1, prA, rcA, f1A]=sens_spec(reals,results)
Acc=numel(find(results==reals));
Acc=(Acc/numel(reals))*100;

    M=confusionmat(reals,results);
    % TN FP
    % FN TP
    prec=(M(2,2)/(M(2,2)+M(1,2)));
    rec=(M(2,2)/(M(2,2)+M(2,1)));
    f1=2*prec*rec/(prec+rec);

prec(isnan(prec))=1;
rec(isnan(rec))=1;
f1(isnan(f1))=1;
prA=prec.*100;
rcA=rec.*100;
f1A=f1.*100;

end
