## Transfer Learning with Keras on Cats-Dogs Dataset

This example shows training Keras NN to classify cats and dogs.
The approach is inspired by [this classical article](https://blog.keras.io/building-powerful-image-classification-models-using-very-little-data.html).
Dataset should be taken [from Kaggle](https://www.kaggle.com/tongpython/cat-and-dog)

This sample assumes the following directory structure under `base_dir`, as well as [standard imports](Standard-Imports):
```
# - training_set
#    + cats
#    + dogs
# - test_set
#    + cats
#    + dogs
```

First, let's get classes descriptor:
```python
train_dir = os.path.join(base_dir,'training_set')
test_dir = os.path.join(base_dir,'test_set')
classes = mp.get_classes(train_dir)
```

We can use `ImageDataGenerator` from Keras to perform some pre-processing on images:

```python
transform = keras.preprocessing.image.ImageDataGenerator(
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest')

scale_transform = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
```

Let's make sure that it is working. In the code sample below, we take 2 images from dataset, and apply 5 transforms on each:
```python
(mp.get_datastream(train_dir,classes=classes,ext=".jpg")
| pshuffle
| take(2)
| mp.apply('filename','orig_image',lambda fn: cv2.imread(fn))
| mp.apply('orig_image','transformed_image', transform.random_transform, eval_strategy=mp.EvalStrategies.OnDemand)
| mp.apply('transformed_image','scaled_image', lambda x: mpui.im_resize_pad(x,size=(150,150)), eval_strategy=mp.EvalStrategies.OnDemand)
| mp.apply('scaled_image', 'image', lambda x: x/255., eval_strategy=mp.EvalStrategies.OnDemand)
| pcycle | take(10)
| mp.select_field('image')
| pexec(functools.partial(mpui.show_images,cols=2)))
```

