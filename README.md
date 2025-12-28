Predicting Track Age from Song Features using Deep Learning


ITCS3156 Final Project
Cael Bergquist




Introduction
Music is often considered an abstract art form that resists quantification, representing the creative expression of artists rather than following strict algorithmic patterns. However, musical trends and production techniques evolve significantly over time, leaving measurable fingerprints in audio characteristics. This project investigates whether these temporal patterns are strong enough to predict a song's release year based solely on its audio features.
Using a dataset of 10,000 songs spanning from the 1950s to the 2020s, we develop a deep neural network to predict release years from 14 quantifiable song attributes including danceability, energy, acousticness, and tempo. The challenge is substantial: a naive baseline model that always predicts the mean year achieves a Mean Absolute Error (MAE) of 16.77 years. Our objective is to significantly surpass this baseline, demonstrating that the model has successfully learned meaningful temporal patterns in music evolution.


Data
Our data originates from a Kaggle dataset containing 10,000 songs spanning seven decades (1950s-2020s). Each song is characterized by 14 numerical features from Spotify's audio analysis algorithms:
Track Duration (ms): Length of the song in milliseconds
Explicit: Binary indicator of explicit content (0 or 1)
Popularity: Spotify popularity score (0-100)
Danceability: How suitable the track is for dancing (0-1)
Energy: Perceptual measure of intensity and activity (0-1)
Key: Musical key the track is in (0-11)
Loudness: Overall loudness in decibels (typically -60 to 0)
Speechiness: Presence of spoken words (0-1)
Acousticness: Confidence measure of acoustic instrumentation (0-1)
Instrumentalness: Predicts whether a track contains no vocals (0-1)
Liveness: Detects presence of an audience (0-1)
Valence: Musical positiveness/happiness (0-1)
Tempo: Beats per minute measured in milliseconds
Time Signature: Most are 4, sometimes 3 or 6

Raw features exist on vastly different scales. Tempo typically ranges from 60-200 BPM while danceability is bounded between 0 and 1. Without normalization, features with larger magnitudes would disproportionately influence the model. We applied z-score normalization to all features by subtracting the average value and dividing by the standard deviation. This transformation centers each feature at zero with unit variance, ensuring equal initial importance during training.
 The original dataset also exhibited inconsistent date formatting, with some entries showing full dates and others showing only years. A parsing function was implemented to extract the year from all format variations, dropping entries where year extraction failed (less than 0.1% of data). Next, our dataset was balanced per decade to decrease bias towards imbalances in the dataset. Initial analysis revealed severe temporal imbalance, with 2010s songs comprising 34.5% of the dataset while 1960s songs represented only 4.2%. This imbalance would bias the model toward predicting recent years. To address this, we balanced the dataset by sampling 927 songs per decade (the median decade count). Overrepresented decades were randomly undersampled, while underrepresented decades were oversampled with replacement. Decades with fewer than 50 songs were excluded due to insufficient data. The final balanced dataset contained 6,489 songs distributed evenly across seven decades (1960s-2020s).

Lastly, our data must be split into train, validation, and testing groups. 70% (4,544 songs) of our data is dedicated to training our model, 15% (974 songs) to validation for hyperparameter tuning and early stopping, and the last 15% is held aside for testing and final performance. Once our song data has been fully loaded and preprocessed, we are ready to build our neural network and get to training. 

Methods
To fit the task at hand, we employ a deep multilayer perceptron neural network implemented in PyTorch. A neural net was chosen for its ability to learn complex, non linear relationships with tabular data and its flexibility in architecture design. Given the subtle, complex patterns linking audio features to time periods, a deep, wide architecture would be necessary.
The final architecture evolved through experimentation. Initial attempts with a shallow 14 - 64 - 32 - 1 network proved insufficient, underfitting the data and failing to capture patterns. After testing, a significantly deeper architecture was settled upon; a 14 - 256 - 128 - 64 - 32 - 1 model. More testing is still needed to determine if this is an optimal setup, size, and shape. 
The model uses ReLU, batch normalization, and dropout on every layer. ReLU (Rectified Linear Unit) activation functions were used throughout for three reasons: they enable learning of complex non linear functions, prevent the vanishing gradient problem that deeper networks struggle with, and are computationally efficient, which is critical for a network with 60,000 parameters. Batch normalization layers normalize activations between hidden layers, stabilizing training by reducing internal covariate shift. This allows for higher learning rates and faster convergence. Dropout randomly deactivates a percent of neurons during training, forcing the network to learn without overfitting to the training data. Dropout is disabled during validation and testing. A few other optimization techniques were used along the way as well. AdamW combines adaptive learning rates per parameter with momentum based updates and L2 regularization. The weight decay parameter penalizes large weights, further discouraging overfitting. A scheduler reduces our learning rate by a factor of 0.5 when validation plateaus for 5 epochs, so our step size decreases with our loss. We use patience metrics to stop training early when our model stops making progress. If validation fails to improve for 15 consecutive epochs, training terminates and the best performing model is restored. Lastly, our loss is calculated with MSE, or mean squared error, which averages the squared differences between predicted and actual years. This penalizes very wrong answers more than small ones. 


Even after all these optimization techniques and fixes, we still had one more issue to fix, and it was skewing our results terribly. Above you see an early testing result, which shows almost no correlation between actual and predicted year, and that's because that was the case. We even see one prediction off by over 2000 years. Recall our untrained MAE is 16.77 years. Our new model left training with an MAE of 36.03 years, which is 114.9% worse than the untrained prediction. 
This major error and huge loss values came down to a fundamental error. While all other columns were being normalized, the predicted year remained as is, between 1960 and 2020. By normalizing the year output, the model accuracy skyrocketed. Now the model only had to predict small numbers, such as -2 or +2, instead of large values like 2000. After training, values are denormalized for understandable evaluation. 
Our current model contains around 60,000 trainable parameters that are initialized as random numbers. The size of our training dataset is 4,544 songs, divided by 32 into 142 batches, which update weights every epoch. Without running into early stopping, our 60,000 parameters are updated 14,200 times. 
The training process starts with a forward pass to compute the predictions for 32 songs. Our prediction is then compared to the actual year of the song, and we can calculate our loss. 60,000 parameters are then updated via backpropagation before our hyperparameters are updated with AdamW. After each epoch, the model evaluates on the validation set without updating weights. Over the course of training, which is typically 50-100 epochs before early stopping, the parameters are updated approximately 7,000-14,000 times.

Results

 After fixing our normalization issue, all that was left was tweaking hyperparameters, such as dropout rate, learning rate, batch size, epochs, etc. Our current model has shown great improvement and success from previous trials. We decreased our MAE from 16.77 to 8.02, and our median error to just 5.69 years, meaning our model improved by 52.2% relative to guessing the mean. 
In the model above we can clearly see a trend between the correct and predicted year. Stopping early at epoch 83 and completing data processing, training, plotting, and evaluation in just around half a minute. Between epoch 10 and 80 our training loss drops from .44 to .27, and our validation loss drops from .47 to .41. Our error percentiles are as follows; 25th: 2.58 years, 50th: 5.69 years, 75th: 11.05 years, 95th: 25.38 years. The learning rate scheduler activated multiple times during training, reducing LR from 0.001 to 0.0005 to 0.00025 as validation improvements slowed. Early stopping prevented overfitting by terminating training when validation loss began plateauing, despite continued training loss reduction.



Conclusion

 Our 52.2% improvement over baseline demonstrates that audio features do encode meaningful temporal information. Features like acousticness (declining over time as electronic production increased), loudness (rising due to the loudness war), and energy likely contributed most to successful predictions. However, the remaining 8 year MAE highlights the fundamental difficulty of the task. Many musical characteristics cycle across decades, and modern production capabilities allow artists to recreate vintage sounds. The model occasionally confuses decades separated by 20-40 years when songs share stylistic elements. One of the biggest and few improvements I could see the model taking on is incorporating a genre metric, however this proved difficult to implement, and many songs skate the line on which genre they fall under. My original goal of this project was to predict genre using all the other metrics, however the dataset I was working with was simply lacking data. 

This project successfully demonstrates that deep learning can extract temporal patterns from audio features, achieving meaningful improvement over naive baselines. The challenges encountered, particularly the target normalization issue, provided valuable lessons in the critical importance of data preprocessing at all stages of the pipeline. While an 8 year average error reflects the inherent difficulty in predicting music eras from audio alone, the model's significant improvement from baseline guesses represent strong performance on an ambiguous prediction task.






References and Acknowledgement

https://www.geeksforgeeks.org/deep-learning/getting-started-with-pytorch/

https://docs.pytorch.org/docs/stable/index.html 

https://www.google.com/url?sa=t&rct=j&q=&esrc=s&source=video&cd=&cad=rja&uact=8&ved=2ahUKEwjpw8zSuKmRAxVb8MkDHSwsMyYQtwJ6BAgSEAI&url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3DmozBidd58VQ&usg=AOvVaw2Z79gtVNkaL994CS2Yefqh&opi=89978449 

https://matplotlib.org/stable/index.html 

https://claude.ai/new 

https://scikit-learn.org/stable/user_guide.html 

Multiple sources (Docs, videos, guides) were used to understand and implement libraries and techniques into my project, especially when using PyTorch and Matplotlib. Claude was also used to troubleshoot, layout code, and build methods for tasks like date-time parsing. 




https://github.com/CaelBergquist/Predicting-Track-Age-from-Song-Features-using-Deep-Learning
