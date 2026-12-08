function [Beta,R,Y]=QRG_ELM(H,T)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A Solving Algorithm (Algorithm 2 QRG-ELM) for Extreme learning machine(ELM) 
%in "A Novel Solving Algorithm for ELM Models in Online Sequential Learning
% and Federated Learning Scenarios"
% Authors: Zhihong Miao and Qing He
% Email:  miaozhh@21cn.com, Heqing@ict.ac.cn
% 2026.12.4
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%Input:  
%  H:    N*l,  the hidden layer output matrix with respect to the N input samples 
%                  in ELM
%  T:    N*m,  the target matrix corresponding to the N input samples
%Output:
%  Beta: l*m,  the weight matrix connecting the hidden layer to the output layer 
%  R:    r*l,  the intermediate result, and upper trapezoidal with row full rank
%  Y:    r*m,  the intermediate result, corresponding to the target T
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

  [N,L]=size(H); 
  m=size(T,2);
  tol=eps;       %computational accuracy
  Omega=[H,T];
  
  %% Step 1: The Tailored QR Factorization Algorithm
  r=0;  t=min(N,L);
  for k=1:t
      %Apply Householder transformation
      for j=k:L
          d=Omega(k:N,j)'*Omega(k:N,j);
          if d>tol
            r=r+1; break;
          end
      end     
      x=Omega(k:N,j); 
      [v,beta]=house(x); 
      Omega(k:N,j:(L+m))=Omega(k:N,j:(L+m))-beta*v*v'*Omega(k:N,j:(L+m)); 
  end
  R=Omega(1:r,1:L); Y=Omega(1:r,(L+1):(L+m));    %The intermediate results
   
  %% Step 2:  Reduced Greville's Method
  J=eye(L,L); Beta=zeros(L,m);  
  for k=1:r
        ck=R(k,:)*J;  delta=ck*ck';  
        bk=ck'/delta;
        Beta=Beta-bk*R(k,:)*Beta+bk*Y(k,:);
        J=J-bk*ck;
  end
end
function [v,beta]=house(x)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%Computing the Householder Vector
%From Golub:<<Matrix Compututations>> 4th edition, Page 236.
% H=I-beta*v'*v
% Hx=alpha*e_1
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   
   m=length(x);
   sigma=x(2:m,:)'*x(2:m,:);
   tol=m*eps(sigma); 
   v=[1;x(2:m,:)];
   
   if(sigma<tol) & (x(1,1)>=tol)    
          beta=0;
   elseif (sigma<tol) & (x(1,1)<tol)  
          beta=-2;
   else
       mu=sqrt(x(1,1)*x(1,1)+sigma);
       if x(1,1)<=tol
           v(1,1)=x(1,1)-mu;
       else
           v(1,1)=-sigma/(x(1,1)+mu);
       end
       beta=2*v(1,1)*v(1,1)/(sigma+v(1,1)*v(1,1));
       v=v/v(1,1);
   end
end
