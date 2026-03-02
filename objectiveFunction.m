function [R,tsmvalue,net,info] = objectiveFunction(x)
% %% 导入特征数据、当天的风速数据
% %% 导入特征数据、当天的风速数据
load N
% res = xlsread('data1.xlsx');
% %%  数据分析
% num_size = 0.875;                              % 训练集占数据集比例
outdim = 1;                                  % 最后一列为输出
% num_samples = size(res, 1);                  % 样本个数
% res = res(randperm(num_samples), :);         % 打乱数据集（不希望打乱时，注释该行）
% num_train_s = ceil(num_size * num_samples)+1; % 训练集样本个数
f_ = size(res, 2) - outdim;                  % 输入特征维度
% 
% %%  划分训练集和测试集
% P_train = res(1: num_train_s, 1: f_)';
% T_train = res(1: num_train_s, f_ + 1: end)';
% M = size(P_train, 2);
% 
% P_test = res(num_train_s + 1: end, 1: f_)';
% T_test = res(num_train_s + 1: end, f_ + 1: end)';
% N = size(P_test, 2);
% 
% %%  数据归一化
% [p_train, ps_input] = mapminmax(P_train, 0, 1);
% p_test = mapminmax('apply', P_test, ps_input);
% 
% [t_train, ps_output] = mapminmax(T_train, 0, 1);
% t_test = mapminmax('apply', T_test, ps_output);
% 
% %%  数据平铺
% %   将数据平铺成1维数据只是一种处理方式
% %   也可以平铺成2维数据，以及3维数据，需要修改对应模型结构
% %   但是应该始终和输入层数据结构保持一致
% p_train =  double(reshape(p_train, f_, 1, 1, M));
% p_test  =  double(reshape(p_test , f_, 1, 1, N));
% T_train =  double(t_train)';
% Ytest  =  double(t_test )';
% 
% %%  数据格式转换
% for i = 1 : M
%     XTrain{i, 1} = p_train(:, :, 1, i);
% end
% 
% for i = 1 : N
%     XTest{i, 1}  = p_test( :, :, 1, i);
% end
% 
% for i = 1:M
%     YTrain{i,1} = T_train(i,1)
% end
%% 将优化目标参数传进来的值 转换为需要的超参数
learning_rate = x(1);            %% 学习率
KerlSize = round(x(2));          %% 卷积核大小
NumNeurons = round(x(3));        %% 神经元个数

%% 网络搭建
lgraph = layerGraph();

% 添加层分支
% 将网络分支添加到层次图中。每个分支均为一个线性层组。
tempLayers = sequenceInputLayer([f_, 1, 1],"Name","sequence");
lgraph = addLayers(lgraph,tempLayers);

tempLayers = [
    convolution2dLayer(KerlSize,32,"Name","conv","Padding","same")
    batchNormalizationLayer("Name","batchnorm")
    reluLayer("Name","relu")
    maxPooling2dLayer([3 3],"Name","maxpool","Padding","same")
    flattenLayer("Name","flatten_1")
    fullyConnectedLayer(25,"Name","fc_1")];
lgraph = addLayers(lgraph,tempLayers);

tempLayers = flattenLayer("Name","flatten");
lgraph = addLayers(lgraph,tempLayers);

tempLayers = lstmLayer(NumNeurons,"Name","gru1");
lgraph = addLayers(lgraph,tempLayers);

tempLayers = [
    FlipLayer("flip3")
    lstmLayer(NumNeurons,"Name","gru2")];
lgraph = addLayers(lgraph,tempLayers);

tempLayers = [
    concatenationLayer(1,3,"Name","concat")
    selfAttentionLayer(1,10,"Name","selfattention")
    fullyConnectedLayer(1,"Name","fc")
    regressionLayer("Name","regressionoutput")];
lgraph = addLayers(lgraph,tempLayers);

% 清理辅助变量
clear tempLayers;

% 连接层分支
% 连接网络的所有分支以创建网络图。
lgraph = connectLayers(lgraph,"sequence","conv");
lgraph = connectLayers(lgraph,"sequence","flatten");
lgraph = connectLayers(lgraph,"flatten","gru1");
lgraph = connectLayers(lgraph,"flatten","flip3");
lgraph = connectLayers(lgraph,"gru1","concat/in1");
lgraph = connectLayers(lgraph,"gru2","concat/in2");
lgraph = connectLayers(lgraph,"fc_1","concat/in3");

%% 设置训练参数
options = trainingOptions('adam', ...   % adam 梯度下降算法
    'MaxEpochs',50, ...                % 最大训练次数 300
    'GradientThreshold',1,...           % 渐变的正阈值 1
    'ExecutionEnvironment','cpu',...    % 网络的执行环境 cpu
    'InitialLearnRate',learning_rate,...% 初始学习率 0.01
    'LearnRateSchedule','none',...      % 训练期间降低整体学习率的方法 不降低
    'Shuffle','every-epoch',...         % 每次训练打乱数据集
    'SequenceLength',200,...             % 序列长度 24
    'MiniBatchSize',20,...              % 训练批次大小 每次训练样本个数20
    'Verbose',true);                    % 有关训练进度的信息不打印到命令窗口中

%% 训练网络
[net,info] = trainNetwork(XTrain,YTrain, lgraph, options);

%% 测试与评估
YPredicted = net.predict(XTest);  
YPredicted = cell2mat(YPredicted)
tsmvalue = YPredicted;

%% 计算误差
% 过程
error2 = YPredicted-Ytest;            % 测试值和真实值的误差  
[~,len]=size(Ytest);                  % len获取测试样本个数，数值等于testNum，用于求各指标平均值
SSE1=sum(error2.^2);                  % 误差平方和
MAE1=sum(abs(error2))/len;            % 平均绝对误差
MSE1=error2*error2'/len;              % 均方误差
RMSE1=MSE1^(1/2);                     % 均方根误差
MAPE1=mean(abs(error2./mean(Ytest))); % 平均百分比误差
r=corrcoef(Ytest,YPredicted);         % corrcoef计算相关系数矩阵，包括自相关和互相关系数
R1=r(1,2); 
R=MAPE1;
display(['本批次MAPE:', num2str(R)]);
end

