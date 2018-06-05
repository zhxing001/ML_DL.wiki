# 参考
1. [基于深度学习的布标检测技术演进](https://www.cnblogs.com/skyfsm/p/6806246.html)。
2. 七月在线RCNN扩展课程。

# 1. 从分类到检测。
分类已经学习过了四大网络(AlexNet,VGG,InceptionNer,ResNet)，对于一个分类问题，数据量足够的话，根据分类复杂性搭建不同深度的卷积神经网络就基本可以解决这个问题了。具体的工业实现的话肯定会有这样或者那样的问题，就需要具体问题具体分析了。
分类的前提是我们能拿到一个目标的纯净图像(尽可能少的包含背景)，我们拿来训练的图像一般也是这样的，这是一个计算机视觉中的一个基本任务。
![图像分类](https://upload-images.jianshu.io/upload_images/5252065-7bf21430d6cdecff.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)
在实际的工程中，这样的分类问题是不现实的，我们通常拿到的图片或者视频往往包含不止一个物体，或者这种物体不占图片的主要内容。下面这张图片显示了物体分类定位识别方面所要解决的问题。
![](https://upload-images.jianshu.io/upload_images/5252065-b95802e372efbca1.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

单目标：
classification：分类问题。
classification+localization：分类加定位。
多目标：
object detection:定位不同目标并且识别，画出其矩形框。
instance segmentation:定位不同目标并识别，画出其边缘。

从左至右难度是逐渐递增的。RCNN系列的论文主要是针对于第三类的问题，即Object Detection。这种问题简单的来说就是图像识别+定位。

**图像识别：** 输出图片的类别及置信率。

![](https://upload-images.jianshu.io/upload_images/5252065-3c4e5234e8de5f51.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

**图像定位:**  输出方框在图片中的位置。

![](https://upload-images.jianshu.io/upload_images/5252065-9a89abc6698dc574.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

如同我们上面所说的，CNN已经可以完成大部分的图像识别(分类)任务了，所以需要解决的问题主要是定位。
定位问题的思路主要有两种：
#### a.看做是回归问题。
即把(x,y,w,h)看做是图像的函数，通过训练一个神经网络。来获得方框的位置。之所以看做是回归是因为x,y,w,h这种组合的量是足够大的，所以不能当做分类来做。另外框的位置和图像的边缘，颜色等信息是有关的，所以做一个回归还是有道理的。

![](https://upload-images.jianshu.io/upload_images/5252065-38f56242321b9c5d.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)
>1. 先搭建一个识别图像的神经网络。
在AlexNet VGG GoogleLenet上fine-tuning一下就可以了：
![](https://upload-images.jianshu.io/upload_images/5252065-0ddc5f91d51f330c.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)
>2. 在上面的神经网络的尾部展开(前面CNN前面保持不变，对CNN的结尾做出改进，加了两个头，一个用来分类一个用来回归)
![](https://upload-images.jianshu.io/upload_images/5252065-01453ce2b998c204.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)
>3. 回归损失用L2距离损失就可以。训练使用SGD来训练。
>4. 预测截断可以把两个头部拼在一起，实现不同的功能。 

需要做两次fine-tuning，第一次在AlexNet上做，第二次将头部改成回归，前面的卷积部分不变，再做一次。

回归的这个头加在哪里呢？有不同的思路可以采用：
1. 加在最后一个卷积层后面（如VGG）
2. 加在最后一个全连接层后面（如R-CNN）

**note：** 实际上做回归比作分类要难得多，回归的训练收敛的时间也较长，所以实际工程中应该设法将回归问题改为分类问题，上面的网络也采用了classification的网络来计算卷积部分的权值，然后在这个基础上再进行回归的训练。

#### b. 在原图上取图像窗口。
一种显而易见的思路是用各种大小不等的框来遍历整张图片，输入到CNN，然后根据CNN得到的class





