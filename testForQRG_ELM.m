function testForQRG_ELM()
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%This m file mainly tests the QRG_ELM algorithm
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
  N=100;   %Number of training data samples
  TrainData=-5+10*rand(N,1);    %Input data
  TrainLabel=sinc(TrainData);   %Target data
 
 
 %% ELM model parameters
 L=15;                  %Number of ELM hidden layer nodes
 n=size(TrainData,2);   %Input data dimension
 W=-1+2*rand(L,n);      %Weight matrix connecting the input nodes to the hidden nodes
 bias=-1+2*rand(L,1);   %threshold vector of the hidden nodes
 
 %% Hidden layer output H and Target data T
 [H,T]=HiddenLayerOutput(W,bias,TrainData,TrainLabel); 
 
 %% Solver QRG-ELM 
 Beta=QRG_ELM(H,T);  %the weight vector connecting the hidden nodes to the output nodes.

 %% verify
 X=(-5:0.1:5)';
 [Y,Z]=preFunc(W,bias,Beta,X);

 
 %% Show
 figure(1)
  plot(x, y, 'r-', 'DisplayName', 'y=sinc(x)');
   hold on;
  plot(X, Z,  'b--', 'DisplayName', 'y=ELMModel(x)');
  legend show;
 title('Batch learning ELM models using QRG_ELM')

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
      Z=H*Beta;    
      
      Y=zeros(N,m);
      for i=1:N
         [m,j]=max(Z(i,:));
          Y(i,j)=1;
      end
end
