%% 清除内存、清除屏幕
clc
clear

%% 导入特征数据、当天的风速数据
load N
% res = xlsread('data3.xlsx');
% %%  数据分析
% num_size = 0.9;                              % 训练集占数据集比例
% outdim = 1;                                  % 最后一列为输出
% num_samples = size(res, 1);                  % 样本个数
% %res = res(randperm(num_samples), :);         % 打乱数据集（不希望打乱时，注释该行）
% num_train_s = ceil(num_size * num_samples)-1; % 训练集样本个数
% f_ = size(res, 2) - outdim;                  % 输入特征维度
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
%     YTrain{i,1} = T_train(i,1)
% end
% 
% for i = 1 : N
%     XTest{i, 1}  = p_test( :, :, 1, i);
% end

% for i = 1:M
%     YTrain{i,1} = T_train(i,1)
% end
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% 开普勒优化算法KOA信息 
Nplan = 5;               %% 搜索个体（行星）的数量
Tmax = 2;                %% 最大函数评估次数
lb = [0.0001, 1, 5];     %% 变量下界(学习率，卷积核大小，神经元个数)
ub = [0.01, 100, 160];      %% 变量上界(学习率，卷积核大小，神经元个数)
dim = 3;                 %% 有几个需要优化的参数就是几维

%% 开普勒优化CNN超参数 
[Best_score, Best_pos, KOA_curve, bestPred, bestNet, bestInfo] = KOA(Nplan, Tmax, ub, lb, dim); %% 目标函数在KOA的objectiveFunction中
% 显示优化结果
disp(['优化所得参数分别为' num2str(Best_pos)]);
   
%% 绘制适应度曲线
figure
plot(KOA_curve,LineWidth=2,Color=[1	0 0.4]);                                 %% 颜色映射为玫红色R为1; G为0; B为0.4
title('开普勒优化算法KOA适应度曲线')

%% 优化结果导出
Best_Cost = Best_score;         %% 最佳适应度
Best_Solution = Best_pos;       %% 最佳网络参数
bestPred = bestPred;            %% 最佳预测值
bestNet = bestNet;              %% 最佳网络
bestInfo = bestInfo;            %% 最佳训练曲线

%% %%%%%%%%%%%%%%%%%%%  绘制优化迭代曲线  %%%%%%%%%%%%%%%%%%%%%%%
%% 损失迭代变化曲线
num_iterations = size(bestInfo.TrainingLoss,2);
train_curve = smooth((bestInfo.TrainingLoss),2) ;%% 损失曲线
% 定义角度范围（由内到外）
theta = linspace(0, 2*pi, num_iterations); % 用于闭合圆形
% 转换训练曲线数据为极坐标系下的数据（半径由高到低）
rho = max(train_curve) - train_curve;

% 绘制极坐标图
figure;
polarplot(theta, rho, 'Color', [0.875 0 1], 'LineWidth', 3);
% 设置极坐标图属性
ax = gca;                              % 获取当前轴句柄
ax.RAxis.Label.String = '训练误差';     % 设置半径标签
ax.ThetaAxis.Label.String = '迭代次数'; % 设置角度标签
ax.RAxis.Label.FontSize = 12;          % 设置标签字体大小
ax.ThetaAxis.Label.FontSize = 12;
ax.RLim = [0, max(rho)];       % 设置半径范围
ax.RTick = [];
title('损失迭代变化曲线', 'FontSize', 14);

%% RMSE迭代变化曲线
num_iterations = size(bestInfo.TrainingRMSE,2);
RMSE_curve = smooth((bestInfo.TrainingRMSE),2) ;%% 损失曲线
% 定义角度范围（由内到外）
theta = linspace(0, 2*pi, num_iterations); % 用于闭合圆形
% 转换训练曲线数据为极坐标系下的数据（半径由高到低）
rho = max(RMSE_curve) - RMSE_curve;

% 绘制极坐标图
figure;
polarplot(theta, rho, 'Color', [0 0.25 1], 'LineWidth', 3);
% 设置极坐标图属性
ax = gca;                              % 获取当前轴句柄
ax.RAxis.Label.String = '训练误差';     % 设置半径标签
ax.ThetaAxis.Label.String = '迭代次数'; % 设置角度标签
ax.RAxis.Label.FontSize = 12;          % 设置标签字体大小
ax.ThetaAxis.Label.FontSize = 12;
ax.RLim = [0, max(rho)];       % 设置半径范围
ax.RTick = [];
title('RMSE迭代变化曲线', 'FontSize', 14);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% 绘制某层的特征图，实现特征可视化
%激活某一层
LayersNeed = activations(bestNet,XTrain,'flatten','OutputAs','channels');% flatten层的特征

% 分析前4个训练样本
figure;
for i = 1:4                                                   % 前4个样本特征图 i的不能超过训练集单元的个数
    LayersFeature = reshape(cell2mat(LayersNeed(i,:)),18,[]); %根据analyzeNetwork分析结果，构造合适尺寸的特征图18*24
    subplot(2, 2, i);                                         % 创建该层的第i个子图
    image(LayersFeature, 'CDataMapping', 'scaled');
    colormap(hsv);
    xlim([1, size(LayersFeature, 2)]);  % 限制坐标轴
    ylim([1, size(LayersFeature, 1)]);  % 限制坐标轴
    axis off; % 关闭坐标轴显示
    box on;
    title(['特征图', num2str(i)]);       % 添加特征图标题
end

%% 计算误差
% 过程
error2 = bestPred-Ytest;              % 测试值和真实值的误差  
[~,len]=size(Ytest);                  % len获取测试样本个数，数值等于testNum，用于求各指标平均值
SSE1=sum(error2.^2);                  % 误差平方和
MAE1=sum(abs(error2))/len;            % 平均绝对误差
MSE1=error2*error2'/len;              % 均方误差
RMSE1=MSE1^(1/2);                     % 均方根误差
MAPE1=mean(abs(error2./mean(Ytest))); % 平均百分比误差
r=corrcoef(Ytest,bestPred); % corrcoef计算相关系数矩阵，包括自相关和互相关系数
R1=r(1,2); 

%% 绘图
figure
plot(Ytest,'-*','Color',[0 0.625 1],'LineWidth',2);
hold on
plot(bestPred,'-o','Color',[1 0 0.86],'LineWidth',2);
legend('真实值','预测值');
xlabel('预测样本');
ylabel('预测结果');
string={'测试集预测结果对比';['MAPE=' num2str(MAPE1)]};
title(string)
grid