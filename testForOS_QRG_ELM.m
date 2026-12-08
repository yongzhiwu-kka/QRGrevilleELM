function mainForOS_QRG_ELM()
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%This m file verifies the online sequential learning process(OS_QRG_ELM algorithm)
% or federated learning 
%Here, the training data will be divided into two groups and the model will 
%be trained sequentially.
% Authors: Zhihong Miao and Qing He
% Email:  miaozhh@21cn.com, Heqing@ict.ac.cn
% 2026.12.4
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear all 
clc

 %% The function to be fitted
  x=-5:0.1:5;
  y=sinc(x);
 
 %% Generate training data 
  %The first set of training data
  N1=50;   %Number of training data samples
  TrainData1=-5+5*rand(N1,1);    %Input data
  TrainLabel1=sinc(TrainData1);   %Target data
 
  %The second set of training data
  N2=50;
  TrainData2=0.0+5*rand(N2,1);    %Input data
  TrainLabel2=sinc(TrainData2);   %Target data  
  
  
 
 %% ELM model parameters
   L=15;                  %Number of ELM hidden layer nodes
   n=size(TrainData1,2);   %Input data dimension
   W=-1+2*rand(L,n);      %Weight matrix connecting the input nodes to the hidden nodes
   bias=-1+2*rand(L,1);   %threshold vector of the hidden nodes
 
 %% The training process of Model 1
   %Hidden layer output H and Target data T
   [H1,T1]=HiddenLayerOutput(W,bias,TrainData1,TrainLabel1); 
   %Calculate the intermediate result
   [R1,Y1]=tailoredQR(H1,T1);
 
 %% The training process of Model 2
   %Hidden layer output H and Target data T
   [H2,T2]=HiddenLayerOutput(W,bias,TrainData2,TrainLabel2); 
    %Calculate the intermediate result
   [R2,Y2]=tailoredQR(H2,T2);
   
 %% Model merging 
   [R,Y]=MergeELM(R1,Y1,R2,Y2);
    Beta=ReducedGreville(R,Y);   %the weight vector connecting the hidden nodes to the output nodes.
 
 %% verify
 X=(-5:0.1:5)';
 [Y,Z]=preFunc(W,bias,Beta,X);
 plot(X,Z)
 
 %% Show
 figure(1)
 plot(x, y, 'r-', 'DisplayName', 'y=sinc(x)');
  hold on;
 plot(X,Z, 'b--', 'DisplayName', 'y=ELMModel(x)');
 legend show;
 title('Online sequential learning or federated learning ELM models')
 

end

%Activation function
function y=sigmoid(x)
    y=1./(1+exp(-x));
end
%Hidden layer output H of an ELM model and Target data T
function [H,T]=HiddenLayerOutput(W,bias,TrainData,TrainLabel)
     [N,n]=size(TrainData); 
     H=sigmoid(TrainData*W'+repmat(bias',N,1));     
     T=TrainLabel;
end
%The fitting function
function [Y,Z]=preFunc(W,bias,Beta,X)
     [N,n]=size(X);
      L=size(W,1);
      m=size(Beta,2);
      H=sigmoid(X*W'+repmat(bias',N,1));  
      %For regression model 
      Z=H*Beta;          
      %For classification model
      Y=zeros(N,m);  
      for i=1:N
         [m,j]=max(Z(i,:));
          Y(i,j)=1;
      end
end
