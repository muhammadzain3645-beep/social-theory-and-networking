function c=makemat(a,b)
l=unique([a(:)' b(:)']);
c=zeros(numel(l));
for i=l
    for j=l
        
        c(i,j)=numel(find(a==j & b==i));
    end
end

end