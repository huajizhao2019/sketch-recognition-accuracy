%Using Deep Network Designer to prepare a network for learning. 

%Load Image Data

folderName = "dataset";

%Create an image datastore. 
imds = imageDatastore(folderName, ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames");
%Display some sample images.
numImages = numel(imds.Labels);
idx = randperm(numImages,16);
I = imtile(imds,Frames=idx);
figure
imshow(I)
%Extract the class names and the number of classes.
classNames = categories(imds.Labels);
numClasses = numel(classNames);
%Partition the data into training, validation, and testing data sets. Use 70% of the images for training, 15% for %validation, and 15% for testing. The splitEachLabel function splits the image datastore into three new %datastores.
[imdsTrain,imdsValidation,imdsTest] = splitEachLabel(imds,0.7,0.15,0.15,"randomized");

%Load untrained Network
load("matlab_net250_35_resnet18.mat");


%Specify Training Options

options = trainingOptions("adam", ...
    ValidationData=imdsValidation, ...
    ValidationFrequency=5, ...
    Plots="training-progress", ...
    Metrics="accuracy", ...
    Verbose=true);
%Train Neural Network

net_trained_res18_35 = trainnet(imdsTrain,net_250_35,"crossentropy",options);

%Test Neural Network
inputSize = net_trained_res18_35.Layers(1).InputSize(1:2);

YTest = minibatchpredict(net_trained_res18_35,imdsTest);
YTest = scores2label(YTest,classNames);
%Visualize the classification accuracy in a confusion chart.
TTest = imdsTest.Labels;
figure
confusionchart(TTest,YTest);
%Classify New Image

im = imread("2.jpg");

im = imresize(im,inputSize(1:2));
X = single(im);
%Classify the image. 
scores = predict(net_trained_res18_35,X);
[label,score] = scores2label(scores,classNames);
%Display the image with the predicted label and the corresponding score.
figure
imshow(im)
title(string(label) + " (Score: " + gather(score) + ")")


%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright"}
%---
