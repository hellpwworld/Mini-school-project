# %%
import numpy as np
import pandas as pd
from keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import random
import os

# %% [markdown]
# # Test GPU

# %%
import tensorflow as tf

print(tf.test.is_gpu_available())
print(tf.config.list_physical_devices('GPU'))

# %% [markdown]
# <h1>Define Constant<h1>

# %%
FAST_RUN=False
IMAGE_WIDTH=32
IMAGE_HEIGHT=32
IMAGE_SIZE=(IMAGE_WIDTH,IMAGE_HEIGHT)
IMAGE_CHANNELS=3

# Note: the original training images are not included in this GitHub version.
# This section is kept to show how the image importing pipeline was written.
train_image_dir = "./images/train"

# %% [markdown]
# <h1>Prepare Training Data<h1>

# %%
filenames=os.listdir(train_image_dir)
categories=[]
for filename in filenames:#count amount if file
    category=filename.split('.')[0]
    if category=='dog':
        categories.append(1)
    else:
        categories.append(0)
df=pd.DataFrame(
    {
        'filename':filenames,
        'category':categories
    }
)

# %%
df['category'].value_counts().plot.bar()

# %%
sample=random.choice(filenames)
image=load_img(train_image_dir + "/" + sample)
plt.imshow(image)

# %% [markdown]
# <h1>Create model object from adding layer

# %%
from keras.models import Sequential 
from keras.layers import Conv2D,MaxPooling2D,Dropout,Flatten,Dense,Activation,BatchNormalization
model=Sequential()#create class(method)
#adding layer(function)
model.add(Conv2D(32, (3,3),activation='relu',input_shape=(IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_CHANNELS)))
# model.add(BatchNormalization())
# model.add(MaxPooling2D(pool_size=(2,2)))
# model.add(Dropout(0.25))
# #create more layer
# model.add(Conv2D(64,(3,3),activation='relu'))
# model.add(BatchNormalization())
# model.add(Dropout(0.25))

# model.add(Conv2D(128,(3,3),activation='relu'))
# model.add(BatchNormalization())
# model.add(MaxPooling2D(pool_size=(2,2)))
# model.add(Dropout(0.25))

model.add(Flatten())
# model.add(Dense(512,activation='relu'))
# model.add(BatchNormalization())
# model.add(Dropout(0.5))
model.add(Dense(2))
# model.add(Dense(2, activation='softmax'))
#compling model by use these function
model.compile(loss='categorical_crossentropy',optimizer='adam',metrics=['accuracy'])

model.summary()

# %% [markdown]
# # Callbacks

# %%
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# %%
#stop if it is too long 
earlystop=EarlyStopping(patience=10)

# %%
learning_rate_reduction=ReduceLROnPlateau(monitor='val_acc',patience=2,verbose=1,factor=0.5,min_lr=0.00001)

# %%
callbacks=[earlystop,learning_rate_reduction]

# %% [markdown]
# # Prepare Data

# %%
df['category']=df['category'].replace({0:'cat',1:'dog'})

# %%
from sklearn.model_selection import train_test_split

# %%
train_df,validate_df=train_test_split(df,test_size=0.20,random_state=42)
train_df


# %%
train_df=train_df.reset_index(drop=True)
validate_df=validate_df.reset_index(drop=True)
train_df

# %%
train_df['category'].value_counts().plot.bar()

# %%
total_train=train_df.shape[0]
total_validate=validate_df.shape[0]
batch_size=16

# %% [markdown]
# # Training Generator

# %%
#Data augmentation
train_datagen=ImageDataGenerator(
    rotation_range=15,
    rescale=1./255,#rescaling size of rgb by divide by 255
    shear_range=0.1,#เอียงเข้าแกน z
    zoom_range=0.2,#zoom 20 %
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)
train_generator=train_datagen.flow_from_dataframe(
    train_df,
    train_image_dir,
    x_col='filename',
    y_col='category',
    target_size=IMAGE_SIZE,
    class_mode='categorical',
    batch_size=batch_size
)

# %% [markdown]
# <h1>See how our generator work

# %%
example_df=train_df.sample(n=1).reset_index(drop=True)
example_generator=train_datagen.flow_from_dataframe(
    example_df,
    train_image_dir,
    x_col='filename',
    y_col='category',
    target_size=IMAGE_SIZE,
    class_mode='categorical'
)

# %%
plt.figure(figsize=(12,12))
for i in range(0,15):
    plt.subplot(5,3,i+1)
    for X_batch,Y_batch in example_generator:
        image=X_batch[0]
        plt.imshow(image)
        break
plt.tight_layout()
plt.show()

# %% [markdown]
# # Fit model

# %%
val_df=validate_df.sample(n=1).reset_index(drop=True)
val_generator=train_datagen.flow_from_dataframe(
    validate_df,
    train_image_dir,
    x_col='filename',
    y_col='category',
    target_size=IMAGE_SIZE,
    class_mode='categorical'
)

# %%
epochs=3
history=model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    validation_steps=total_validate//batch_size,
    steps_per_epoch=total_train//batch_size,
    callbacks=callbacks
)


