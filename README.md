# QRGrevilleELM: A Novel Solving Algorithm for ELM Models in Online Sequential Learning and Federated Learning Scenarios


A solving algorithm (QRG-ELM) for Extreme Learning Machine(ELM) models has been proposed in the paper “A Novel Solving Algorithm for ELM Models in Online Sequential Learning and Federated Learning Scenarios”. Unlike traditional solving algorithms in ELM, QRG-ELM does not require finding the M-P inverse; instead directly provides the least-squares solution of the ELM model. A tailored QR factorization algorithm is embedded in QRG-ELM to preprocess the hidden layer output matrix H, and a reduced Greville's method is proposed to quickly solve the least-squares problem.  In order to achieve online sequential learning or federated learning based on QRG-ELM, a merging algorithm was developed. This merging algorithm efficiently uses the sparsity of intermediate results from models, reducing complexity. Utilizing the merging technique, an online sequential learning paradigm and an on-device federated learning framework are enabled.

## Runtime environment:  MATLAB R2020a and above version

## Installation:  All m files are placed in the same directory.  

## Files description:

1. tailoredQR.m: This file implements QR transformation by using the Tailored QR algorithm (Algorithm 1 in the paper)
2. ReducedGreville.m: This file implements the reduced Greville's method(Theorem 2 in the paper). Note that the input R of the algorithm requires an upper trapezoidal matrix with full row rank.
3. QRG_ELM.m:  A Solving Algorithm (Algorithm 2 QRG-ELM) for Extreme learning machine(ELM). It combines the tailored QR algorithm and the reduced Greville's method. This file is mainly used for batch learning of ELM model. 
4. MergeELM.m: This file implements the merging process of ELM Model 1 and ELM Model 2. The input is the intermediate result of Model 1 and Model 2, and the output is the intermediate result of the joint model. (Algorithm 3 in the paper). This file is mainly used in online sequential learning and federated learning of ELM models.
5. testForQRG_ELM.m:  This file is used to test the QRG_ELM algorithm and provides the main steps for batch training ELM models using the QRG_ELM algorithm.
6. testForOS_QRG_ELM.m: This file is used to test the OS_QRG_ELM algorithm and provides the main steps on how to use it for online sequential learning or federated learning ELM models.
