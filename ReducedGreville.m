function  Beta=ReducedGreville(R,Y)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%The reduced Greville's method (Theorem 2)
%in "A Novel Solving Algorithm for ELM Models in Online Sequential Learning
% and Federated Learning Scenarios"
% Authors: Zhihong Miao and Qing He
% Email:  miaozhh@21cn.com, Heqing@ict.ac.cn
% 2026.12.4
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%Input:  
%  R:    r*l,  the intermediate result of ELM model, 
%              and upper trapezoidal with row full rank
%  Y:    r*m,  the intermediate result of ELM model, corresponding to the target T
%Output:
%  Beta: l*m,  the weight matrix connecting the hidden layer to the output layer 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
     [r,L]=size(R); m=size(Y,2);
     J=eye(L,L); Beta=zeros(L,m);  
     for k=1:r
        ck=R(k,:)*J;  delta=ck*ck';  
        bk=ck'/delta;
        Beta=Beta-bk*R(k,:)*Beta+bk*Y(k,:);
        J=J-bk*ck;
     end
end