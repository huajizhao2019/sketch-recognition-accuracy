

% ========== 1. Load pretrained model ==========
inputSize = net_trained_res18_35.Layers(1).InputSize; % size of model

% ========== 2. Get every folder name ==========
rootDir = 'dataset';
imds = imageDatastore(rootDir, ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames");
classNames = categories(imds.Labels);

subFolderList = dir(rootDir);

subFolderList = subFolderList([subFolderList.isdir]);
subFolderList = subFolderList(~ismember({subFolderList.name},{'.','..'}));

totalSample = 0;
correctCount = 0;
resultTable = table(); 

% ========== 3. Get every sub-folder ==========
for fIdx = 1:length(subFolderList)
    folderName = subFolderList(fIdx).name; % true type
    folderName=string(folderName);
    imgDir = fullfile(rootDir, folderName);

    % Get all images
    imgFiles = dir(fullfile(imgDir, '*.png'));
    imgFiles = [imgFiles; dir(fullfile(imgDir, '*.jpg'))];
    imgFiles = [imgFiles; dir(fullfile(imgDir, '*.jpeg'))];
    imgFiles = [imgFiles; dir(fullfile(imgDir, '*.bmp'))];
    imgFiles = [imgFiles; dir(fullfile(imgDir, '*.tif'))];

    if isempty(imgFiles)
        fprintf('folder【%s】 no images，skiped\n', folderName);
        continue;
    end

    % get every image in current folder
    for imIdx = 1:length(imgFiles)
        imgPath = fullfile(imgFiles(imIdx).folder, imgFiles(imIdx).name);

        try
            % read image
            img = imread(imgPath);
            % translate to be 3-channel
            if size(img,3)==1
                img = cat(3,img,img,img);
            end
            % resize image
            imgResized = imresize(img, inputSize(1:2));

            % ========== predict ==========
           
            imgResized=single(imgResized);
            scores = predict(net_trained_res18_35,imgResized);
            [predLabelStr,score] = scores2label(scores,classNames);
            predLabelStr=string(predLabelStr);

            totalSample = totalSample + 1;
            % predict type = folder name?
            isCorrect = strcmpi(predLabelStr, folderName);

            if isCorrect
                correctCount = correctCount + 1;
            end

            % save into result table
            newRow = table(string(imgFiles(imIdx).name), string(folderName), string(predLabelStr), isCorrect,...
                'VariableNames',{'ImageName','TrueLabel','PredLabel','IsCorrect'});
            resultTable = [resultTable; newRow];

        catch ME
            fprintf('read/predict：%s，error：%s\n', imgPath, ME.message);
            continue;
        end
    end
end

%% ========== output count result ==========
fprintf('\n==== class count ====\n');
fprintf('total image count：%d\n', totalSample);
fprintf('curracy count：%d\n', correctCount);
if(totalSample >0)
    top1Acc = correctCount / totalSample;
    fprintf('Top-1 curracy：%.4f\n', top1Acc);
else
    fprintf('no effencial samples\n');
end
% save the result into csv file

writetable(resultTable,'classification_result.csv');
