import os
import sys

# Check Python version first
if sys.version_info >= (3, 12):
    print("WARNING: You are running Python version {}.{}. TensorFlow may not be compatible.".format(sys.version_info.major, sys.version_info.minor))
    print("Recommended version: Python 3.9, 3.10, or 3.11")
    print("-" * 30)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
except ImportError:
    print("CRITICAL ERROR: TensorFlow is not installed.")
    print("Please install it using: pip install tensorflow")
    print("Note: If you are on Python 3.12+, you might need to install an older Python version.")
    sys.exit(1)

import numpy as np
import matplotlib.pyplot as plt

def main():
    print("Initializing Fruit Classification Model...")
    print(f"TensorFlow Version: {tf.__version__}")
    
    # Paths
    TRAIN_PATH = "train1"
    VAL_PATH = "val1"
    TEST_PATH = "test1"
    
    IMG_SIZE = (100, 100)
    BATCH_SIZE = 32
    
    if not os.path.exists(TRAIN_PATH):
        print(f"Error: Dataset not found at {os.path.abspath(TRAIN_PATH)}")
        return

    # 1. Load Data
    print("Loading Training Data...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )

    print("Loading Validation Data...")
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_PATH,
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes.")

    # 2. Optimize Data Pipeline
    AUTOTUNE = tf.data.AUTOTUNE
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
    ])

    def prepare(ds, shuffle=False, augment=False):
        if shuffle:
            ds = ds.shuffle(1000)
        if augment:
            ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
        return ds.cache().prefetch(buffer_size=AUTOTUNE)

    train_ds = prepare(train_ds, shuffle=True, augment=True)
    val_ds = prepare(val_ds)

    # 3. Build Model
    print("Building Model...")
    model = models.Sequential([
        layers.Rescaling(1./255, input_shape=(100, 100, 3)),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.2),
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=['accuracy'])

    # 4. Train
    print("Starting Training (Press Ctrl+C to stop)...")
    EPOCHS = 10
    early_stopping = callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stopping]
    )
    
    print("Training Complete.")
    
    # 5. Evaluate
    if os.path.exists(TEST_PATH):
        print("Evaluating on Test Set...")
        test_ds = tf.keras.utils.image_dataset_from_directory(
            TEST_PATH,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode='int'
        )
        loss, acc = model.evaluate(test_ds)
        print(f"Final Test Accuracy: {acc*100:.2f}%")
        
    # Save Model
    model.save("fruit_model.keras")
    print("Model saved to fruit_model.keras")

if __name__ == "__main__":
    main()
