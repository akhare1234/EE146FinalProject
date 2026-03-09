clc
clear
close all

%% Step 1: Load the traffic sign image dataset
dataFolder = "archive/Train";

trafficData = imageDatastore(dataFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

%% Step 2: Keep only selected sign categories
chosenSigns = ["1","2","13","14","17"];

trafficData = subset(trafficData, ismember(trafficData.Labels, chosenSigns));

%% Step 3: Display number of images per class
countEachLabel(trafficData)

%% Step 4: Divide dataset into training and testing sets
[trainingSet, testingSet] = splitEachLabel(trafficData,0.7,'randomized');

%% Step 5: Generate HOG descriptors for training images

for k = 1:numel(trainingSet.Files)

    currentImage = readimage(trainingSet,k);

    currentImage = imresize(currentImage,[64 64]);

    if size(currentImage,3) == 3
        currentImage = rgb2gray(currentImage);
    end

    hogTrain(k,:) = extractHOGFeatures(currentImage);

end

trainingLabels = trainingSet.Labels;

%% Step 6: Train the classifier using SVM

svmModel = fitcecoc(hogTrain,trainingLabels);

%% Step 7: Compute HOG descriptors for test images

for k = 1:numel(testingSet.Files)

    currentImage = readimage(testingSet,k);

    currentImage = imresize(currentImage,[64 64]);

    if size(currentImage,3) == 3
        currentImage = rgb2gray(currentImage);
    end

    hogTest(k,:) = extractHOGFeatures(currentImage);

end

testingLabels = testingSet.Labels;

%% Step 8: Predict the class of each test image

predictedSigns = predict(svmModel,hogTest);

%% Step 9: Calculate classification accuracy

modelAccuracy = mean(predictedSigns == testingLabels);

fprintf("Accuracy: %.2f%%\n", modelAccuracy*100);

%% Step 10: Display confusion matrix for evaluation

figure
confusionchart(testingLabels,predictedSigns)
title("Traffic Sign Classification Confusion Matrix")

%% Step 11: Map numeric labels to readable sign names

signDictionary = containers.Map( ...
    ["1","2","13","14","17"], ...
    ["Speed Limit 30","Speed Limit 50","Yield","Stop","No Entry"]);

%% Step 12: Visualize predictions on random test images

randomSamples = randperm(numel(testingSet.Files),9);

figure

for k = 1:9

    subplot(3,3,k)

    displayImage = readimage(testingSet,randomSamples(k));
    imshow(displayImage)

    actualClass = char(testingLabels(randomSamples(k)));
    predictedClass = char(predictedSigns(randomSamples(k)));

    actualName = signDictionary(actualClass);
    predictedName = signDictionary(predictedClass);

    title("Actual: " + actualName + " | Predicted: " + predictedName)

end