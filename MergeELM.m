function [R,Y]=MergeELM(R1,Y1,R2,Y2)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% The Algorithm (Algorithm 3) of Merging two ELM models in 
% "A Novel Solving Algorithm for ELM Models in Online Sequential Learning
% and Federated Learning Scenarios"
%
% This algorithm merges the intermediate results of Model 1 and Model 2 
% into the intermediate result of the joint model
%
% Authors: Zhihong Miao and Qing He
% Email:  miaozhh@21cn.com, Heqing@ict.ac.cn
% 2026.12.4Merging two ELM models
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%Input:  
%  (R1,Y1):    n1*(l+m),  the intermediate result of Model 1,
%                         R1 must be an upper trapezoidal with row full rank
%  (R2,Y2):    n2*(l+m),  the intermediate result of Model 2, 
% %                       R2 must be an upper trapezoidal with row full rank  
%Output:
%  (R,Y): r*(l+m),  the intermediate result of the joint model,
%                   R is an upper trapezoidal with row full rank
%                   Y  corresponding to the target T
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

     tol=eps;
     [n1,L]=size(R1);
     [n2,L]=size(R2);
     
     %% The matrix with a larger number of rows is placed at the front end
     if n2>n1
          Gamma=[R2,Y2;
              R1,Y1];
          Nmax=n2;
          Nmin=n1;
     else
         Gamma=[R1,Y1;
                R2,Y2];
          Nmax=n1;
          Nmin=n2;
     end   
    
    %% Step 1: Givens Tranformation 
     for i=1:Nmax  % i represents the i-th row of R1,         
         t=min(Nmin,i);
         for j=Nmax+1:Nmax+t   %j represents the jth row of R2
           v=[Gamma(i,i);Gamma(j,i)];
           delta=sqrt(v'*v);
           if delta>tol
                 c=Gamma(i,i)/delta; s=Gamma(j,i)/delta;
                 Rt=Gamma(i,:);
                 Gamma(i,:)=c*Rt+s*Gamma(j,:);
                 Gamma(j,:)=-s*Rt+c*Gamma(j,:);
           end
         end
     end
     R=Gamma(1:Nmax,1:L);
     Y=Gamma(1:Nmax,L+1:end);
    
     %Step 2: the tailored QR Tranformation    
     H0=Gamma(Nmax+1:end,Nmax+1:L);
     T0=Gamma(Nmax+1:end,(L+1):end);
     [N0,L0]=size(H0); m=size(T0,2);
     Omega=[H0,T0];  
     r=0;  t=min(N0,L0);
     
     %% Step 2. the tarlored QR algorithm
     for k=1:t 
      %Apply Householder transformation
        for j=k:L0
          d=Omega(k:N0,j)'*Omega(k:N0,j);
          if d>tol
            r=r+1; break;
          end
        end     
        x=Omega(k:N0,j); 
        [v,beta]=house(x); 
        Omega(k:N0,j:(L0+m))=Omega(k:N0,j:(L0+m))-beta*v*v'*Omega(k:N0,j:(L0+m)); 
     end
     R=[R;
        [zeros(r,Nmax),Omega(1:r,1:L0)]];
     Y=[Y;Omega(1:r,(L0+1):end)];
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



