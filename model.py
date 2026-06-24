import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Miscellaneous packages
import time                                           #for calculating elapsed time for training tasks
import os                                             #for checking if file exists
import socket                                         #for getting FQDN of local machine
import math                                           #square root function
import sys
# Packages from scikit-learn
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV       #for hyperparameter optimization
from sklearn.model_selection import cross_val_score    #for cross fold validation
from sklearn.metrics         import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score
from sklearn.preprocessing   import StandardScaler

from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.ensemble        import RandomForestClassifier
# function to show missing values in dataset

def get_type_missing(df):
    df_types = pd.DataFrame()
    df_types['data_type'] = df.dtypes
    df_types['missing_values'] = df.isnull().sum()
    return df_types.sort_values(by='missing_values', ascending=False)
# Affiche un Heatmap colore
#function to create a confusion matrix

def visualize_confusion_matrix(y_test_label, y_pred):
    #
    ## Calculate accuracy
    #accuracy = accuracy_score(y_test_label, y_pred)
    #print("Accuracy:", accuracy)
    #
    # Confusion Matrix
    cm = confusion_matrix(y_test_label, y_pred)
    #
    # visualize confusion matrix with more detailed labels
    # https://medium.com/@dtuk81/confusion-matrix-visualization-fc31e3f30fea
    #
    group_names = ['True Negative','False Positive','False Negative','True Positive']
    group_counts = ["{0:0.0f}".format(value) for value in cm.flatten()]
    group_percentages = ["{0:.2%}".format(value) for value in cm.flatten()/np.sum(cm)]
    labels = [f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(group_names,group_counts,group_percentages)]
    labels = np.asarray(labels).reshape(2,2)
    plt.figure(figsize=(3.5, 2.0))  #default figsize is 6.4" wide x 4.8" tall, shrink to 3.5" wide 2.0" tall
    sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=False)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.show()

    # use the .ravel function to pull out TN,TP,FN,TP
    # https://analytics4all.org/2020/05/07/python-confusion-matrix/
    TN, FP, FN, TP = cm.ravel()

    # calculate different metrics
    Accuracy = (( TP + TN) / ( TP + TN + FP + FN))
    Sensitivity = TP / (TP + FN)
    Specificity = TN / (TN + FP)
    GeometricMean = math.sqrt(Sensitivity * Specificity)

    # Precision is the ratio of true positive predictions to the total number of positive predictions made by the model
    # average=binary for  binary classification models, average=micro for multiclass classification, average=weighted to match classification_report
    Precision = precision_score(y_test_label, y_pred, average='weighted')

    # Recall is the ratio of true positive predictions to the total number of actual positive instances in the data.
    # average=binary for  binary classification models, average=micro for multiclass classification, average=weighted to match classification_report
    Recall = recall_score(y_test_label, y_pred, average='weighted')

    # F1-score is a metric that considers both precision and recall, providing a balance between the two.
    # average=binary for  binary classification models, average=micro for multiclass classification, average=weighted to match classification_report
    F1 = f1_score(y_test_label, y_pred, average='weighted')

    # add details below graph to help interpret results
    print('\n\n')
    print('Confusion matrix\n\n', cm)
    print('\nTrue Negatives  (TN) = ', TN)
    print('False Positives (FP) = ', FP)
    print('False Negatives (FN) = ', FN)
    print('True Positives  (TP) = ', TP)
    print ('\n')
    print ("Accuracy:       ", Accuracy)
    print ("Sensitivity:    ", Sensitivity)
    print ("Specificity:    ", Specificity)
    print ("Geometric Mean: ", GeometricMean)
    print ('\n')
    print ("Precision:       ", Precision)
    print ("Recall:          ", Recall)
    print ("f1-score:        ", F1)

    print('\n------------------------------------------------\n')
    # We want TN and TP to be approximately equal, because this indicates the dataset is well balanced.
    # If TN and TP are very different, it indicates imbalanced data, which can lead to low accuracy due to overfitting
    #if (TN/TP*100 < 40 or TN/TP*100 > 60):   #we want TN and TP to be approximately 50%, if the values are below 40% or over 60%, generate a warning
    #    print("WARNING: the confusion matrix shows that TN and TP are very imbalanced, may lead to low accuracy!")
    #
    return cm, Accuracy, Sensitivity, Specificity, GeometricMean, Precision, Recall, F1
# Wrapper pratique
#function to report on model accuracy (TP, FP, FN, FP), precision, recall, f1-score
# this function does not provide anything additional to the results from the previous function

def model_classification_report(cm, y_test_label, y_pred):
    report = classification_report(y_test_label, y_pred, digits=4)
    print('\n')
    print("Classification Report: \n", report)
    print('\n\n\n')
# function to show elapsed time for running notebook

# start a timer so we can calculate the total runtime of this notebook
notebook_start_time = time.time()  #seconds since epoch

def show_elapsed_time():
    #
    # Get the current time as a struct_time object
    current_time_struct = time.localtime()

    # Format the struct_time as a string (yyyy-mm-dd HH:MM:SS format)
    current_time_str = time.strftime("%Y-%m-%d %H:%M:%S", current_time_struct)

    # Display the current time in HH:MM:SS format
    print("Current Time:", current_time_str)

    # show a running total of elapsed time for the entire notebook
    notebook_end_time = time.time()  #seconds since epoch
    print(f"The entire notebook runtime so far is {(notebook_end_time-notebook_start_time)/60:.0f} minutes")

show_elapsed_time()
accuracy_rf_undersampled_unoptimized  = 0
accuracy_rf_undersampled_optimized    = 0

accuracy_svm_undersampled_unoptimized = 0
accuracy_svm_undersampled_optimized   = 0

accuracy_knn_undersampled_unoptimized = 0
accuracy_knn_undersampled_optimized   = 0
accuracy_lr_undersampled_unoptimized  = 0
accuracy_lr_undersampled_optimized    = 0

best_params_rf                        = ""
best_params_svm                       = ""
best_params_knn                       = ""
best_params_lr                        = ""

accuracy_ensemble_voting              = 0

cv_count                              = 10  #number of cross-validation folds
df=pd.read_csv('/content/drive/MyDrive/EdgeSet/ML-EdgeIIoT-dataset.csv')
#view dimensions of dataset (rows and columns)
print ("Rows,columns in dataset:", df.shape)
print(df['Attack_type'].value_counts()) # print the number of each type of attack

# Sum the counts of each type of attack
print(df['Attack_type'].value_counts().sum())
# show a running total of elapsed time for the entire notebook
show_elapsed_time()
# look at the values in all of the features

feature_names = df.columns.tolist()

for feature_name in feature_names:
    if feature_name in df.columns:
        print('\n')
        print(f"------------------")
        print(f"{feature_name}")
        print(f"------------------")
        print(df[feature_name].value_counts())
print(df['frame.time'].value_counts().head())

print("\nNull Values:")
print(df['frame.time'].isna().sum())
# converting to datetime
def convert_to_datetime(value):
    try:
         return pd.to_datetime(value)
    except:
        return np.nan

# skip the time-consuming conversion because we drop this feature later
#df['frame.time'] = df['frame.time'].apply(convert_to_datetime)
# Validating IP address

print(df['ip.src_host'].value_counts().head())
print('_________________________________________________________')
print(df['ip.dst_host'].value_counts().head())
print('_________________________________________________________')
print(df['arp.src.proto_ipv4'].value_counts().head())
print('_________________________________________________________')
print(df['arp.dst.proto_ipv4'].value_counts().head())
df['mqtt.topic'].value_counts()
# how many 0 (normal) and 1 (attack) values do we have?
df['Attack_label'].value_counts()
plt.figure(figsize=(15, 6))
sns.countplot(data=df, x='Attack_label', hue='Attack_type', edgecolor='black', linewidth=1)
plt.title('Attack Label vs Attack Type', fontsize=20)
plt.show()
import plotly.express as px

fig = px.pie(df, names='Attack_label', title='Distribution of Attack Labels')
fig.show()
fig = px.pie(df, names='Attack_type', title='Distribution of Attack Type')
fig.show()
#view dimensions of dataset (rows and columns)
print ("Rows,columns in dataset:", df.shape)
# Identifying columns that are entirely NaN (empty) or have all zero values
empty_or_zero_columns = df.columns[(df.isnull().all())
| (df == 0).all()   | (df == 1).all() | (df == 1.0).all()
| (df == 0.0).all() | (df == 2).all() | (df == 2.0).all()]

# Displaying the identified columns
empty_features = empty_or_zero_columns.tolist()

print("These columns are all empty features:")
print(empty_features)


for feature in empty_features:
  if feature in df.columns:
    df.drop(feature, axis=1, inplace=True)
    print("Dropping empty feature:", feature)
#view dimensions of dataset (rows and columns)
print ("Rows,columns in dataset:", df.shape)
# drop these features

feature_names = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4","arp.dst.proto_ipv4",
                "http.file_data","http.request.full_uri","icmp.transmit_timestamp",
                "http.request.uri.query", "tcp.options","tcp.payload","tcp.srcport",
                "tcp.dstport", "udp.port", "mqtt.msg", "icmp.unused", "http.tls_port", 'dns.qry.type',
                'dns.retransmit_request_in', "mqtt.msg_decoded_as", "mbtcp.trans_id", "mbtcp.unit_id", "http.request.method", "http.referer",
                "http.request.version", "dns.qry.name.len", "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]

# potential_drop_list = ['arp.opcode']

for feature_name in feature_names:
  if feature_name in df.columns:
    df.drop(feature_name, axis=1, inplace=True)
    print("Dropping feature:", feature_name)
#view dimensions of dataset (rows and columns)
print ("Rows,columns in dataset after dropping features:", df.shape)
df['Attack_label'].groupby(df['tcp.flags.ack']).value_counts(normalize=True)
# hence we group by is prefered
#view dimensions of dataset (rows and columns)
print ("Rows,columns in dataset:", df.shape)

#Lebel Encoding
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['Attack_label'] = le.fit_transform(df['Attack_label'])

df['Attack_label'].value_counts()

# The final column in the dataset is Attack_type, and will contain one of these values:

# Display unique values in the "Attack_type" column
unique_attack_types = df['Attack_type'].unique()
print("Unique Attack Types:")
print(unique_attack_types)
# separate X and y variables (independent and dependent variables)

X = df.drop(['Attack_label', 'Attack_type'], axis=1)
y_label = df['Attack_label']
y_type = df['Attack_type']

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

#split
X_train, X_test, y_train_label, y_test_label = train_test_split(X, y_label, test_size=0.2, random_state=42)

#class blancing
from imblearn.under_sampling import RandomUnderSampler  #may need to install with: conda install -c conda-forge imbalan
# Initialize RandomUnderSampler
rus = RandomUnderSampler(sampling_strategy=1, random_state=42)
# Apply Random Under Sampling
X_train_resampled, y_train_label_resampled = rus.fit_resample(X_train, y_train_label)

print("Class balance before resampling")
print(y_train_label.value_counts())
print('\n')
print("Class balance after resampling")
print(y_train_label_resampled.value_counts())
# BUG ALERT - classes are not balanced!
# I think this is because we are using label encoding of the Attack_type feature, not the Attack_label feature

# confirm the classes are balanced

# the final column in the dataframe is named "Attack_label", and will be 0 f the data is normal,
# or 1 if the data indicates an attack.

# Figure out how many rows of each class exist in the dataframe
normal_class = (df[(df['Attack_label'] == 0)])
print("Number of rows in   normal class:", (len(normal_class)) )

abnormal_class = (df[(df['Attack_label'] == 1)])
print(f"Number of rows in abnormal class:", (len(abnormal_class)) )

total_rows = len(abnormal_class) + len(normal_class)
print(f"Total Number of rows (normal+abnormal): {total_rows}" )

balance = len(abnormal_class) / total_rows * 100
balance = round(balance,2)

print(f"Percentage of abnormal class in dataset (abnormal/total*100): {balance}%")
if (balance  < 10): print("This dataset is very imbalanced, please beware of overfitting.")
if (balance == 50): print("This dataset is perfectly balanced.")

#feature scalin


if (is_data_scaled == "yes"):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_test_scaled = scaler.transform(X_test)  # Only transform the test set, don't fit
    # Save the values under original names so we can use consistent names in subsequent sections
    X_train_resampled = X_train_scaled
    X_test = X_test_scaled
else:
    print(f"WARNING: dataset is not being scaled, so the results may be skewed due to data distribution!")
# show a running total of elapsed time for the entire notebook
show_elapsed_time()

print(f"The current size of the dataset is:")
print(f"   X_train_resampled       contains", len(X_train_resampled), "rows")
print(f"   y_train_label_resampled contains", len(y_train_label_resampled), "rows")
print(f"\nThe objective of this section is to see if we can speed up the training process by reducing the size of the dataset, but not losing too much accuracy.")

#Reduce datasize
from sklearn.linear_model    import LogisticRegression
# Define a list of fractions to keep
fractions_to_keep = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]

#initialize variables
best_accuracy = 0
best_fraction_to_keep = 0


# Iterate through different fractions
for fraction_to_keep in fractions_to_keep:
    # Randomly subsample the training set
    num_samples_to_keep = int(len(X_train_resampled) * fraction_to_keep)
    random_indices = np.random.choice(len(X_train_resampled), num_samples_to_keep, replace=False)

    X_train_subsampled = X_train_resampled[random_indices]
    y_train_subsampled = y_train_label_resampled.iloc[random_indices]   #use .iloc becaue y_train_label_resampled is a 1-dimensional array

    # Train your model on the subsampled data
    clf = LogisticRegression(max_iter=800, random_state=42)
    clf.fit(X_train_subsampled, y_train_subsampled)

    # Make predictions on the test set
    y_pred = clf.predict(X_test)

    # Evaluate accuracy on the test set
    accuracy = accuracy_score(y_test_label, y_pred)
    print(f"Accuracy on the test set (fraction_to_keep={fraction_to_keep:.4f}): {accuracy:.4f}")

    # Save the accuracy levels for later comparison
    if fraction_to_keep == 0.01: accuracy_001 = accuracy
    if fraction_to_keep == 0.02: accuracy_002 = accuracy
    if fraction_to_keep == 0.05: accuracy_005 = accuracy
    if fraction_to_keep == 0.10: accuracy_010 = accuracy
    if fraction_to_keep == 0.25: accuracy_025 = accuracy
    if fraction_to_keep == 0.50: accuracy_050 = accuracy
    if fraction_to_keep == 0.75: accuracy_075 = accuracy
    if fraction_to_keep == 1.0:  accuracy_100 = accuracy

    # keep track of the best accuracy
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_fraction_to_keep = fraction_to_keep


print(f"The highest accuracy is {best_accuracy:.4f} using the {best_fraction_to_keep} fraction of the dataset")

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

# Visualize the results from the previous cell

# Data extracted from the image
data = {
    'fraction_to_keep': [0.010, 0.020, 0.050, 0.100, 0.250, 0.500, 0.750, 1.000],
    'accuracy': [accuracy_001, accuracy_002, accuracy_005, accuracy_010, accuracy_025, accuracy_050, accuracy_075, accuracy_100]
}

# Create a DataFrame
df = pd.DataFrame(data)

plt.figure(figsize=(10, 6))
plt.plot(df['fraction_to_keep'], df['accuracy'], marker='o')

# Adding titles and labels
plt.title('Accuracy on the Test Set by Fraction of Data Kept')
plt.xlabel('Fraction of Data Kept')
plt.ylabel('Accuracy')

# Adding text for each data point
for i in range(len(df)):
    plt.text(df['fraction_to_keep'][i], df['accuracy'][i], f"{df['fraction_to_keep'][i]*100}%", ha='right')

# Adding grid for better readability
plt.grid(True)

# Save the figure with texts
fig_path_with_text = 'accuracy_vs_data_fraction_with_text.png'
plt.savefig(fig_path_with_text)

# Show the figure
plt.show()

# This cell will programnmatically determine the best_fraction_to_keep, by sacrificing some (small) amount of accuracy for speed.
# Exactly how small?  Let's go with an acceptable loss of 1% of accuracy for better speed.

acceptable_loss_of_accuracy = 0.0100  # 0.01*100= 1%  Tweak this value depending on how much accuracy you are willing to sacrifice

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_100):
    print(f"Using 100% of the dataset gives {accuracy_100*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 1.0

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_075):
    print(f"Using  75% of the dataset gives {accuracy_075*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.75

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_050):
    print(f"Using  50% of the dataset gives {accuracy_050*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.50

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_025):
    print(f"Using  25% of the dataset gives {accuracy_025*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.25

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_010):
    print(f"Using  10% of the dataset gives {accuracy_010*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.10

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_005):
    print(f"Using   5% of the dataset gives {accuracy_005*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.05

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_002):
    print(f"Using   2% of the dataset gives {accuracy_002*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.02

if ((best_accuracy - acceptable_loss_of_accuracy) <= accuracy_001):
    print(f"Using   1% of the dataset gives {accuracy_001*100:.2f}% accuracy, which is an acceptable trade-off between accuracy and speed.")
    best_fraction_to_keep = 0.01

print(f"\nBased on the above calculations, we will keep {best_fraction_to_keep*100:.0f}% of the dataset, which will still provide acceptable accuracy.")

# Based on the accuracy calculations in the previous cell, decide how much of the dataset to keep
fraction_to_keep = best_fraction_to_keep

# Randomly subsample the training set
num_samples_to_keep = int(len(X_train_resampled) * fraction_to_keep)
random_indices = np.random.choice(len(X_train_resampled), num_samples_to_keep, replace=False)

#save the sub-sampled data to temporary variable names
X_train_subsampled = X_train_resampled[random_indices]
y_train_subsampled = y_train_label_resampled.iloc[random_indices]   #use .iloc becaue y_train_label_resampled is a 1-dimensional array

#save the sub-sampled data back to the original variable names that are used in subsequent sections
X_train_resampled = X_train_subsampled
y_train_label_resampled = y_train_subsampled


print(f"After downsampling the data without losing too much accuracy, the new size of the dataset is:")
print(f"   X_train_resampled       contains", len(X_train_resampled), "rows")
print(f"   y_train_label_resampled contains", len(y_train_label_resampled), "rows")

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

#Random Forest
# Create an instance of the RandomForestClassifier model
clf_rf = RandomForestClassifier(n_jobs=-1, random_state=42)

default_params = clf_rf.get_params()
print(f"Training model with default hyperparameters of: {default_params}")

# Fit the model to the training data
clf_rf.fit(X_train_resampled, y_train_label_resampled)

# Predict the labels for the test data
y_pred = clf_rf.predict(X_test)

# Evaluate the model
accuracy = clf_rf.score(X_test, y_test_label)
print("Accuracy:", accuracy)

# save accuracy for later comparison
accuracy_rf_undersampled_unoptimized = accuracy

# call previously defined function to create confusion matrix
cm = visualize_confusion_matrix(y_test_label, y_pred)

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

# Create an instance of the RandomForestClassifier model
clf_rf = RandomForestClassifier(n_jobs=-1)

# Define the hyperparameters to tune
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10],
    'random_state': [42]                 #for reproducible results
}

# Create an instance of GridSearchCV
grid_search = GridSearchCV(clf_rf, param_grid, cv=cv_count, n_jobs=-1)

# Fit the grid search to the training data
grid_search.fit(X_train_resampled, y_train_label_resampled)

# Get the best hyperparameters
best_params = grid_search.best_params_
best_scores = grid_search.best_score_
print("Best Parameters:", best_params)
print("Best Scores:", best_scores)

# Create a new instance of the model with the best hyperparameters
clf_rf = RandomForestClassifier(**best_params)

# Fit the model to the training data
clf_rf.fit(X_train_resampled, y_train_label_resampled)

# Predict the labels for the test data
y_pred = clf_rf.predict(X_test)

# final cross validation
cross_val_score_result = cross_val_score(clf_rf, X_train_resampled, y_train_label_resampled, cv=cv_count)
print(f"Cross validation scores: {cross_val_score_result}")
print(f"Mean cross validation score: {cross_val_score_result.mean()}")
print(f"Standard Deviation cross validation score: {cross_val_score_result.std()}")
rf_crossval_score_mean = cross_val_score_result.mean()  #save mean   crossval score in a variable for later comparison
rf_crossval_score_std  = cross_val_score_result.std()   #save stddev crossval score in a variable for later comparison

# Evaluate the model
Accuracy = accuracy_score(y_test_label, y_pred)
print("Accuracy:", Accuracy)

# save best parameters for later comparison
best_params_rf = best_params

# call previously defined function to create confusion matrix
cm, Accuracy, Sensitivity, Specificity, GeometricMean, Precision, Recall, F1 = visualize_confusion_matrix(y_test_label, y_pred)

# save results calculated for this model for later comparison to other models
accuracy_rf_undersampled_optimized      = Accuracy
sensitivity_rf_undersampled_optimized   = Sensitivity
specificity_rf_undersampled_optimized   = Specificity
geometricmean_rf_undersampled_optimized = GeometricMean
precision_rf_undersampled_optimized     = Precision
recall_rf_undersampled_optimized        = Recall
f1_rf_undersampled_optimized            = F1

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

#SVM
# Create an instance of the model
clf_svm = SVC()

default_params = clf_svm.get_params()
print(f"Training model with default hyperparameters of: {default_params}")

# Fit the model to the training data
clf_svm.fit(X_train_resampled, y_train_label_resampled)

# Predict the labels for the test data
y_pred = clf_svm.predict(X_test)

# Evaluate the model
accuracy = clf_svm.score(X_test, y_test_label)
print("Accuracy:", accuracy)

# save accuracy for later comparison
accuracy_svm_undersampled_unoptimized = accuracy

# call previously defined function to create confusion matrix
cm = visualize_confusion_matrix(y_test_label, y_pred)

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

# Create an instance of the model
clf_svm = SVC()

# Define the hyperparameters to tune
# skip the sigmoid and poly kernels, rarely used
param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear'],
    'probability': [True],               #probability=True is required for VotingClassifier
    'random_state': [42]                 #for reproducible results
}



# Create an instance of GridSearchCV
grid_search = GridSearchCV(clf_svm, param_grid, cv=cv_count, n_jobs=-1)

# Fit the grid search to the training data
print("Performing GridSearchCV")
grid_search.fit(X_train_resampled, y_train_label_resampled)

# Get the best hyperparameters
best_params = grid_search.best_params_
best_scores = grid_search.best_score_
print("Best Parameters:", best_params)
print("Best Scores:", best_scores)

# Create a new instance of model with the best hyperparameters
clf_svm = SVC(**best_params)

# Fit the model to the training data
print("Fitting the model")
clf_svm.fit(X_train_resampled, y_train_label_resampled)

# Predict the labels for the test data
y_pred = clf_svm.predict(X_test)

# final cross validation
cross_val_score_result = cross_val_score(clf_svm, X_train_resampled, y_train_label_resampled, cv=cv_count)
print(f"Cross validation scores: {cross_val_score_result}")
print(f"Mean cross validation score: {cross_val_score_result.mean()}")
print(f"Standard Deviation cross validation score: {cross_val_score_result.std()}")
svm_crossval_score_mean = cross_val_score_result.mean()  #save mean   crossval score in a variable for later comparison
svm_crossval_score_std  = cross_val_score_result.std()   #save stddev crossval score in a variable for later comparison

# Evaluate the model
Accuracy = accuracy_score(y_test_label, y_pred)
print("Accuracy:", Accuracy)

# save best parameters for later comparison
best_params_svm = best_params

# call previously defined function to create confusion matrix
cm, Accuracy, Sensitivity, Specificity, GeometricMean, Precision, Recall, F1 = visualize_confusion_matrix(y_test_label, y_pred)

# save results calculated for this model for later comparison to other models
accuracy_svm_undersampled_optimized      = Accuracy
sensitivity_svm_undersampled_optimized   = Sensitivity
specificity_svm_undersampled_optimized   = Specificity
geometricmean_svm_undersampled_optimized = GeometricMean
precision_svm_undersampled_optimized     = Precision
recall_svm_undersampled_optimized        = Recall
f1_svm_undersampled_optimized            = F1

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

#KNN
# Create an instance of the model with the desired number of neighbors (you can adjust n_neighbors)
clf_knn = KNeighborsClassifier(n_neighbors=5)  # You can change the value of n_neighbors as needed

default_params = clf_knn.get_params()
print(f"Training model with default hyperparameters of: {default_params}")

# Fit the model to the training data
clf_knn.fit(X_train_resampled, y_train_label_resampled)

# Predict the labels for the test data
y_pred = clf_knn.predict(X_test)

# Evaluate the model
accuracy = clf_knn.score(X_test, y_test_label)
print("Accuracy:", accuracy)

# save accuracy for later comparison
accuracy_knn_undersampled_unoptimized = accuracy

# call previously defined function to create confusion matrix
cm = visualize_confusion_matrix(y_test_label, y_pred)

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

# Create an instance of the model
clf_knn = KNeighborsClassifier()

# Define the hyperparameters to tune
param_grid = {
    'n_neighbors': [5,10,15,20,30],
    'weights': ['uniform', 'distance']
}



# Create an instance of GridSearchCV
grid_search = GridSearchCV(clf_knn, param_grid, cv=cv_count, n_jobs=-1)

# Fit the grid search to the training data
grid_search.fit(X_train_resampled, y_train_label_resampled)

# Get the best hyperparameters
best_params = grid_search.best_params_
best_scores = grid_search.best_score_
print("Best Parameters:", best_params)
print("Best Scores:", best_scores)

# Create a new instance of the model with the best hyperparameters
clf_knn = KNeighborsClassifier(**best_params)

# Fit the model to the training data
clf_knn.fit(X_train_resampled, y_train_label_resampled)

# Predict the labels for the test data
y_pred = clf_knn.predict(X_test)

# final cross validation
cross_val_score_result = cross_val_score(clf_knn, X_train_resampled, y_train_label_resampled, cv=cv_count)
print(f"Cross validation scores: {cross_val_score_result}")
print(f"Mean cross validation score: {cross_val_score_result.mean()}")
print(f"Standard Deviation cross validation score: {cross_val_score_result.std()}")
knn_crossval_score_mean = cross_val_score_result.mean()  #save mean   crossval score in a variable for later comparison
knn_crossval_score_std  = cross_val_score_result.std()   #save stddev crossval score in a variable for later comparison

# Evaluate the model
Accuracy = accuracy_score(y_test_label, y_pred)
print("Accuracy:", Accuracy)

# save best parameters for later comparison
best_params_knn = best_params

# call previously defined function to create confusion matrix
cm, Accuracy, Sensitivity, Specificity, GeometricMean, Precision, Recall, F1 = visualize_confusion_matrix(y_test_label, y_pred)

# save results calculated for this model for later comparison to other models
accuracy_knn_undersampled_optimized      = Accuracy
sensitivity_knn_undersampled_optimized   = Sensitivity
specificity_knn_undersampled_optimized   = Specificity
geometricmean_knn_undersampled_optimized = GeometricMean
precision_knn_undersampled_optimized     = Precision
recall_knn_undersampled_optimized        = Recall
f1_knn_undersampled_optimized            = F1

# show a running total of elapsed time for the entire notebook
show_elapsed_time()

print(f"Best parameters for RF:  {best_params_rf}")
print(f"Best parameters for SVM: {best_params_svm}")
print(f"Best parameters for KNN: {best_params_knn}")

# In the previous cell, we have optimized hyperparameters for each of the base classifiers saved in python dictionaries.
# Now we will use the ** unpacking syntax to pass the key-value pairs from the dictionaries as keyword arguments to each classifier constructor.
# This way, the hyperparameters specified in each dictionary are correctly applied when creating each individual classifier.

# Define individual classifiers using hyperparameters calculated earlier
rf_clf  = RandomForestClassifier(**best_params_rf)
svm_clf = SVC(**best_params_svm)  #need probability=True for voting classifier, already set in hyperparameter optimization section
knn_clf = KNeighborsClassifier(**best_params_knn)

print(f"Best parameters for RF:  {rf_clf}")
print(f"Best parameters for SVM: {svm_clf}")
print(f"Best parameters for KNN: {knn_clf}")

##
import matplotlib.pyplot as plt
import numpy as np

# Données
labels = ['Accuracy', 'Precision', 'Recall', 'F1-score']
RF = [93.36, 94.66, 93.36, 93.70]
KNN = [73.65, 87.36, 73.65, 77.10]
SVM = [72.61, 88.35, 72.61, 76.27]
Voting_Clf = [74.53, 88.63, 74.53, 77.89]

x = np.arange(len(labels))  # Emplacements des labels
width = 0.2  # Largeur des barres

fig, ax = plt.subplots(figsize=(10, 6))

# Création des barres
rects1 = ax.bar(x - 1.5*width, RF, width, label='RF', color='skyblue')
rects2 = ax.bar(x - 0.5*width, KNN, width, label='KNN', color='orange')
rects3 = ax.bar(x + 0.5*width, SVM, width, label='SVM', color='lightgreen')
rects4 = ax.bar(x + 1.5*width, Voting_Clf, width, label='Voting_Clf', color='salmon')

# Ajout des valeurs au-dessus des barres
def autolabel(rects):
    """Attacher une étiquette avec la valeur au sommet de chaque barre."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',  # Affiche la valeur avec deux décimales
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # Décalage vertical de 3 points
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)
autolabel(rects4)

# Paramètres du graphique
ax.set_ylabel('Values')
ax.set_title('Comparison of Models on Various Metrics')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 109)  # Ajuste la limite de l'axe y pour bien voir les valeurs
ax.legend()

fig.tight_layout()

plt.show()

###Lime
!pip install lime
#Lime & Random Forest
from lime.lime_tabular import LimeTabularExplainer
# Créer un explainer pour données tabulaires
explainer = LimeTabularExplainer(
    training_data=X_train_resampled,
    training_labels=y_train_label_resampled,
    feature_names=X.columns,
    class_names=['Normal', 'Attack'],
    mode='classification'
)
i = 0
instance = X_test[i]
# Expliquer la prédiction du modèle RandomForest pour cette instance
exp = explainer.explain_instance(
    data_row=instance,
    predict_fn=clf_rf.predict_proba
)
# Affichage textuel
exp.show_in_notebook(show_table=True, show_all=False)

# Ou affichage dans la console
print(exp.as_list())
import numpy as np
from collections import Counter

# Expliquer plusieurs prédictions et agréger les résultats
n_samples = 300
feature_importances = []

for i in np.random.choice(range(len(X_test)), n_samples, replace=False):
    exp = explainer.explain_instance(X_test[i], clf_rf.predict_proba)
    for feature, weight in exp.as_list():
        feature_importances.append(feature)

# Calculer les features les plus fréquentes
global_importance = Counter(feature_importances)
print(global_importance.most_common(10))

##
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
from collections import Counter

# ===============================
# 🔹 Créer l'explainer LIME pour KNN
# ===============================
explainer_knn = LimeTabularExplainer(
    training_data=X_train_resampled,
    training_labels=y_train_label_resampled,
    feature_names=X.columns,
    class_names=['Normal', 'Attack'],
    mode='classification'
)

# ===============================
# 🔹 Explication locale pour une instance
# ===============================
i = 0  # Index de l'instance à expliquer (ici la première)
exp_local_knn = explainer_knn.explain_instance(
    data_row=X_test[i],
    predict_fn=clf_knn.predict_proba  # Utilise ton KNN optimisé
)

# Affichage dans le notebook
exp_local_knn.show_in_notebook(show_table=True, show_all=False)

# Affichage textuel des features les plus importantes
print("🔹 Features les plus importantes pour cette prédiction KNN :")
print(exp_local_knn.as_list())

# Optionnel : sauvegarder en HTML
exp_local_knn.save_to_file('lime_knn_example.html')

# ===============================
# 🔹 Explication globale (top features sur plusieurs instances)
# ===============================
n_samples = 300  # Nombre d'instances aléatoires à analyser
feature_importances = []

for idx in np.random.choice(range(len(X_test)), n_samples, replace=False):
    exp = explainer_knn.explain_instance(X_test[idx], clf_knn.predict_proba)
    for feature, weight in exp.as_list():
        feature_importances.append(feature)

global_importance_knn = Counter(feature_importances)

print("\n🔹 Top 10 features les plus influentes globalement pour KNN :")
print(global_importance_knn.most_common(10))

##
 ===============================
# 🔹 Imports nécessaires
# ===============================
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
from collections import Counter
from sklearn.svm import SVC

# ===============================
# 🔹 Créer et entraîner le SVM avec probabilité activée
# ===============================
clf_svm = SVC(probability=True, random_state=42)
clf_svm.fit(X_train_resampled, y_train_label_resampled)

# ===============================
# 🔹 Créer l'explainer LIME pour le SVM
# ===============================
explainer_svm = LimeTabularExplainer(
    training_data=X_train_resampled,
    training_labels=y_train_label_resampled,
    feature_names=X.columns,
    class_names=['Normal', 'Attack'],
    mode='classification'
)

# ===============================
# 🔹 Explication locale pour une instance
# ===============================
i = 0  # index de l'instance à expliquer
exp_local_svm = explainer_svm.explain_instance(
    data_row=X_test[i],
    predict_fn=clf_svm.predict_proba
)

# Affichage dans le notebook
exp_local_svm.show_in_notebook(show_table=True, show_all=False)

# Affichage textuel des features les plus importantes
print("🔹 Features les plus importantes pour cette prédiction SVM :")
print(exp_local_svm.as_list())

# Optionnel : sauvegarder en HTML
exp_local_svm.save_to_file('lime_svm_example.html')

# ===============================
# 🔹 Explication globale (top features sur plusieurs instances)
# ===============================
n_samples = 300  # nombre d'instances aléatoires à analyser
feature_importances = []

for idx in np.random.choice(range(len(X_test)), n_samples, replace=False):
    exp = explainer_svm.explain_instance(X_test[idx], clf_svm.predict_proba)
    for feature, weight in exp.as_list():
        feature_importances.append(feature)

global_importance_svm = Counter(feature_importances)

print("\n🔹 Top 10 features les plus influentes globalement pour SVM :")
print(global_importance_svm.most_common(10))

###Shap-iq
!pip install shapiq

import shapiq
import numpy as np
import pandas as pd # Import pandas to ensure X.columns works

def predict_proba_positive(X_data):
    return clf_rf.predict_proba(X_data)[:, 1]

# Create explainer for Shapley Values (SV)
explainer_sv = shapiq.TabularExplainer( # Changed to TabularExplainer
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV"
)

# explain an observation (e.g., first test sample)
# Added budget parameter
sv_values = explainer_sv.explain(X_test[0], budget=256)
print(sv_values)
#Visualization
sv_values.plot_force(
    feature_names=X.columns.tolist()   # Use actual feature names from X
)
#Shapiq
explainer_inter = shapiq.TabularExplainer( # Changed to TabularExplainer
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII",     # Shapley Interaction Index
    max_order=2        # interactions to 2 variables
)

interaction_values = explainer_inter.explain(
    X_test[0],
    budget=256         # trade-off accuracy / time
)

print(interaction_values)
#interaction
interaction_values.plot_force(
    feature_names=X.columns.tolist() # Use actual feature names from X
)
##
import shapiq
import numpy as np
import pandas as pd # Import pandas to ensure X.columns works

def predict_proba_positive(X_data):
    return clf_knn.predict_proba(X_data)[:, 1]

# Create explainer for Shapley Values (SV)
explainer_sv = shapiq.TabularExplainer( # Changed to TabularExplainer
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV"
)

# explain an observation (e.g., first test sample)
# Added budget parameter
sv_values = explainer_sv.explain(X_test[0], budget=256)
print(sv_values)
#Visualization
sv_values.plot_force(
    feature_names=X.columns.tolist()   # Use actual feature names from X
)
#Shapiq
explainer_inter = shapiq.TabularExplainer( # Changed to TabularExplainer
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII",     # Shapley Interaction Index
    max_order=2      # interactions to 2 variables
)

interaction_values = explainer_inter.explain(
    X_test[0],
    budget=256         # trade-off accuracy / time
)

print(interaction_values)
#interaction
interaction_values.plot_force(
    feature_names=X.columns.tolist() # Use actual feature names from X
)
##
import shapiq
import numpy as np
import pandas as pd # Import pandas to ensure X.columns works

def predict_proba_positive(X_data):
    return clf_svm.predict_proba(X_data)[:, 1]

# Create explainer for Shapley Values (SV)
explainer_sv = shapiq.TabularExplainer( # Changed to TabularExplainer
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV"
)

# explain an observation (e.g., first test sample)
# Added budget parameter
sv_values = explainer_sv.explain(X_test[0], budget=256)
print(sv_values)
#Visualization
sv_values.plot_force(
    feature_names=X.columns.tolist()   # Use actual feature names from X
)
#Shapiq
explainer_inter = shapiq.TabularExplainer( # Changed to TabularExplainer
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII",     # Shapley Interaction Index
    max_order=2      # interactions to 2 variables
)

interaction_values = explainer_inter.explain(
    X_test[0],
    budget=256         # trade-off accuracy / time
)

print(interaction_values)
#interaction
interaction_values.plot_force(
    feature_names=X.columns.tolist() # Use actual feature names from X
)
##shap-iq test global
import shapiq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def predict_proba_positive(X_data):
    return clf_rf.predict_proba(X_data)[:, 1]

feature_names = X.columns.tolist()

# Sélectionner 200 instances aléatoires du test set
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=200, replace=False)
X_sample = X_test[sample_indices]

# ─────────────────────────────────────────────
# 1. SHAP-IQ — Shapley Values (SV) Global
# ─────────────────────────────────────────────
explainer_sv = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV",
    max_order=1
)

sv_list = []
for i in range(len(X_sample)):
    sv = explainer_sv.explain(X_sample[i], budget=256)
    sv_array = np.array([sv.interactions.get((j,), 0.0) for j in range(X_sample.shape[1])])
    sv_list.append(sv_array)

# Moyenne des valeurs absolues — importance globale
sv_matrix = np.array(sv_list)
global_sv = pd.Series(
    np.abs(sv_matrix).mean(axis=0),
    index=feature_names
).sort_values(ascending=False)

print("=== Importance Globale — Shapley Values (200 instances) ===")
print(global_sv)

# Visualisation
plt.figure(figsize=(12, 6))
global_sv.head(20).plot(kind='bar', color='steelblue')
plt.title("Importance Globale des Features — Shapley Values (RF) — 200 instances")
plt.ylabel("Valeur SHAP moyenne (|SV|)")
plt.xlabel("Features")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 2. SHAP-IQ — Interactions (k-SII) Global
# ─────────────────────────────────────────────
explainer_inter = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII",
    max_order=2
)

inter_list = []
inter_labels = None

for i in range(len(X_sample)):
    inter = explainer_inter.explain(X_sample[i], budget=256)

    labels = []
    values = []

    # Effets principaux (order=1)
    for j in range(X_sample.shape[1]):
        labels.append(feature_names[j])
        values.append(inter.interactions.get((j,), 0.0))

    # Interactions par paires (order=2)
    for j in range(X_sample.shape[1]):
        for k in range(j + 1, X_sample.shape[1]):
            labels.append(f"{feature_names[j]} x {feature_names[k]}")
            values.append(inter.interactions.get((j, k), 0.0))

    if inter_labels is None:
        inter_labels = labels

    inter_list.append(values)

# Moyenne des valeurs absolues — importance globale
inter_matrix = np.array(inter_list)
global_inter = pd.Series(
    np.abs(inter_matrix).mean(axis=0),
    index=inter_labels
).sort_values(ascending=False)

print("\n=== Importance Globale — Interactions SHAP-IQ k-SII (200 instances) ===")
print(global_inter.head(20))

# Visualisation
plt.figure(figsize=(12, 6))
global_inter.head(20).plot(kind='bar', color='coral')
plt.title("Top 20 Interactions Globales — SHAP-IQ k-SII (RF) — 200 instances")
plt.ylabel("Valeur d'interaction moyenne (|k-SII|)")
plt.xlabel("Interactions")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

##
import shapiq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def predict_proba_positive(X_data):
    return clf_rf.predict_proba(X_data)[:, 1]

feature_names = X.columns.tolist()

# Sélectionner 200 instances aléatoires du test set
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=200, replace=False)
X_sample = X_test[sample_indices]

# ─────────────────────────────────────────────
# 1. SHAP-IQ — Shapley Values (SV) Global
# ─────────────────────────────────────────────
explainer_sv = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV",
    max_order=1
)

sv_list = []
for i in range(len(X_sample)):
    sv = explainer_sv.explain(X_sample[i], budget=256)
    sv_array = np.array([sv.interactions.get((j,), 0.0) for j in range(X_sample.shape[1])])
    sv_list.append(sv_array)

sv_matrix = np.array(sv_list)
global_sv = pd.Series(
    np.abs(sv_matrix).mean(axis=0),
    index=feature_names
).sort_values(ascending=False)

print("=== Importance Globale — Shapley Values (200 instances) ===")
print(global_sv)

plt.figure(figsize=(12, 6))
global_sv.head(20).plot(kind='bar', color='steelblue')
plt.title("Importance Globale des Features — Shapley Values (RF) — 200 instances")
plt.ylabel("Valeur SHAP moyenne (|SV|)")
plt.xlabel("Features")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 2. SHAP-IQ — Interactions (k-SII) Global
# sans fixer max_order → shapiq détecte automatiquement
# toutes les interactions existantes (paires, triples, etc.)
# ─────────────────────────────────────────────
explainer_inter = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII"
    # max_order non spécifié → shapiq décide automatiquement
)

inter_list = []
inter_labels = None

for i in range(len(X_sample)):
    inter = explainer_inter.explain(X_sample[i], budget=256)

    # Extraire directement toutes les interactions détectées par shapiq
    # (effets principaux, paires, triples, etc.)
    all_keys = list(inter.interactions.keys())
    all_values = [inter.interactions[k] for k in all_keys]

    # Construire les labels lisibles pour chaque interaction
    labels = []
    for key in all_keys:
        if len(key) == 1:
            labels.append(feature_names[key[0]])
        else:
            labels.append(" x ".join([feature_names[k] for k in key]))

    if inter_labels is None:
        inter_labels = labels

    inter_list.append(all_values)

# Moyenne des valeurs absolues — importance globale
inter_matrix = np.array(inter_list)
global_inter = pd.Series(
    np.abs(inter_matrix).mean(axis=0),
    index=inter_labels
).sort_values(ascending=False)

print("\n=== Importance Globale — Interactions SHAP-IQ k-SII (200 instances) ===")
print(global_inter.head(20))

plt.figure(figsize=(12, 6))
global_inter.head(20).plot(kind='bar', color='coral')
plt.title("Top 20 Interactions Globales — SHAP-IQ k-SII (RF) — 200 instances")
plt.ylabel("Valeur d'interaction moyenne (|k-SII|)")
plt.xlabel("Interactions")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

##
import shapiq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def predict_proba_positive(X_data):
    return clf_knn.predict_proba(X_data)[:, 1]

feature_names = X.columns.tolist()

# Sélectionner 200 instances aléatoires du test set
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=200, replace=False)
X_sample = X_test[sample_indices]

# ─────────────────────────────────────────────
# 1. SHAP-IQ — Shapley Values (SV) Global — KNN
# ─────────────────────────────────────────────
explainer_sv = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV",
    max_order=1
)

sv_list = []
for i in range(len(X_sample)):
    sv = explainer_sv.explain(X_sample[i], budget=256)
    sv_array = np.array([sv.interactions.get((j,), 0.0) for j in range(X_sample.shape[1])])
    sv_list.append(sv_array)

sv_matrix = np.array(sv_list)
global_sv = pd.Series(
    np.abs(sv_matrix).mean(axis=0),
    index=feature_names
).sort_values(ascending=False)

print("=== Importance Globale — Shapley Values KNN (200 instances) ===")
print(global_sv)

plt.figure(figsize=(12, 6))
global_sv.head(20).plot(kind='bar', color='steelblue')
plt.title("Importance Globale des Features — Shapley Values (KNN) — 200 instances")
plt.ylabel("Valeur SHAP moyenne (|SV|)")
plt.xlabel("Features")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 2. SHAP-IQ — Interactions (k-SII) Global — KNN
# max_order=2 → paires d'interactions uniquement
# ─────────────────────────────────────────────
explainer_inter = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII",
    max_order=2        # interactions jusqu'à l'ordre 2 (paires)
)

inter_list = []
inter_labels = None

for i in range(len(X_sample)):
    inter = explainer_inter.explain(X_sample[i], budget=256)

    all_keys = list(inter.interactions.keys())
    all_values = [inter.interactions[k] for k in all_keys]

    # Construire les labels lisibles
    labels = []
    for key in all_keys:
        if len(key) == 1:
            labels.append(feature_names[key[0]])
        else:
            labels.append(" x ".join([feature_names[k] for k in key]))

    if inter_labels is None:
        inter_labels = labels

    inter_list.append(all_values)

# Moyenne des valeurs absolues — importance globale
inter_matrix = np.array(inter_list)
global_inter = pd.Series(
    np.abs(inter_matrix).mean(axis=0),
    index=inter_labels
).sort_values(ascending=False)

print("\n=== Importance Globale — Interactions SHAP-IQ k-SII KNN (200 instances) ===")
print(global_inter.head(20))

plt.figure(figsize=(12, 6))
global_inter.head(20).plot(kind='bar', color='green')
plt.title("Top 20 Interactions Globales — SHAP-IQ k-SII (KNN) — max_order=2 — 200 instances")
plt.ylabel("Valeur d'interaction moyenne (|k-SII|)")
plt.xlabel("Interactions")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

##
import shapiq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def predict_proba_positive(X_data):
    return clf_knn.predict_proba(X_data)[:, 1]

feature_names = X.columns.tolist()

# Sélectionner 200 instances aléatoires du test set
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=200, replace=False)
X_sample = X_test[sample_indices]

# ─────────────────────────────────────────────
# 1. SHAP-IQ — Shapley Values (SV) Global — KNN
# ─────────────────────────────────────────────
explainer_sv = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV",
    max_order=1
)

sv_list = []
for i in range(len(X_sample)):
    sv = explainer_sv.explain(X_sample[i], budget=256)
    sv_array = np.array([sv.interactions.get((j,), 0.0) for j in range(X_sample.shape[1])])
    sv_list.append(sv_array)

sv_matrix = np.array(sv_list)
global_sv = pd.Series(
    np.abs(sv_matrix).mean(axis=0),
    index=feature_names
).sort_values(ascending=False)

print("=== Importance Globale — Shapley Values KNN (200 instances) ===")
print(global_sv)

plt.figure(figsize=(12, 6))
global_sv.head(20).plot(kind='bar', color='steelblue')
plt.title("Importance Globale des Features — Shapley Values (KNN) — 200 instances")
plt.ylabel("Valeur SHAP moyenne (|SV|)")
plt.xlabel("Features")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 2. SHAP-IQ — Interactions (k-SII) Global — KNN
# shapiq détecte automatiquement toutes les interactions
# ─────────────────────────────────────────────
explainer_inter = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII"
    # max_order non spécifié → shapiq décide automatiquement
)

inter_list = []
inter_labels = None

for i in range(len(X_sample)):
    inter = explainer_inter.explain(X_sample[i], budget=256)

    # Extraire dynamiquement toutes les interactions détectées
    all_keys = list(inter.interactions.keys())
    all_values = [inter.interactions[k] for k in all_keys]

    # Construire les labels lisibles
    labels = []
    for key in all_keys:
        if len(key) == 1:
            labels.append(feature_names[key[0]])
        else:
            labels.append(" x ".join([feature_names[k] for k in key]))

    if inter_labels is None:
        inter_labels = labels

    inter_list.append(all_values)

# Moyenne des valeurs absolues — importance globale
inter_matrix = np.array(inter_list)
global_inter = pd.Series(
    np.abs(inter_matrix).mean(axis=0),
    index=inter_labels
).sort_values(ascending=False)

print("\n=== Importance Globale — Interactions SHAP-IQ k-SII KNN (200 instances) ===")
print(global_inter.head(20))

plt.figure(figsize=(12, 6))
global_inter.head(20).plot(kind='bar', color='green')
plt.title("Top 20 Interactions Globales — SHAP-IQ k-SII (KNN) — 200 instances")
plt.ylabel("Valeur d'interaction moyenne (|k-SII|)")
plt.xlabel("Interactions")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

##SVM

import shapiq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def predict_proba_positive(X_data):
    return clf_svm.predict_proba(X_data)[:, 1]

feature_names = X.columns.tolist()

# Sélectionner 200 instances aléatoires du test set
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=200, replace=False)
X_sample = X_test[sample_indices]

# ─────────────────────────────────────────────
# 1. SHAP-IQ — Shapley Values (SV) Global — SVM
# ─────────────────────────────────────────────
explainer_sv = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV",
    max_order=1
)

sv_list = []
for i in range(len(X_sample)):
    sv = explainer_sv.explain(X_sample[i], budget=256)
    sv_array = np.array([sv.interactions.get((j,), 0.0) for j in range(X_sample.shape[1])])
    sv_list.append(sv_array)

sv_matrix = np.array(sv_list)
global_sv = pd.Series(
    np.abs(sv_matrix).mean(axis=0),
    index=feature_names
).sort_values(ascending=False)

print("=== Importance Globale — Shapley Values SVM (200 instances) ===")
print(global_sv)

plt.figure(figsize=(12, 6))
global_sv.head(20).plot(kind='bar', color='steelblue')
plt.title("Importance Globale des Features — Shapley Values (SVM) — 200 instances")
plt.ylabel("Valeur SHAP moyenne (|SV|)")
plt.xlabel("Features")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 2. SHAP-IQ — Interactions (k-SII) Global — SVM
# max_order=2 → effets principaux + paires d'interactions
# ─────────────────────────────────────────────
explainer_inter = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII",
    max_order=2
)

inter_list = []
inter_labels = None

for i in range(len(X_sample)):
    inter = explainer_inter.explain(X_sample[i], budget=256)

    all_keys = list(inter.interactions.keys())
    all_values = [inter.interactions[k] for k in all_keys]

    # Construire les labels lisibles
    labels = []
    for key in all_keys:
        if len(key) == 1:
            labels.append(feature_names[key[0]])
        else:
            labels.append(" x ".join([feature_names[k] for k in key]))

    if inter_labels is None:
        inter_labels = labels

    inter_list.append(all_values)

# Moyenne des valeurs absolues — importance globale
inter_matrix = np.array(inter_list)
global_inter = pd.Series(
    np.abs(inter_matrix).mean(axis=0),
    index=inter_labels
).sort_values(ascending=False)

print("\n=== Importance Globale — Interactions SHAP-IQ k-SII SVM (200 instances) ===")
print(global_inter.head(20))

plt.figure(figsize=(12, 6))
global_inter.head(20).plot(kind='bar', color='red')
plt.title("Top 20 Interactions Globales — SHAP-IQ k-SII (SVM) — max_order=2 — 200 instances")
plt.ylabel("Valeur d'interaction moyenne (|k-SII|)")
plt.xlabel("Interactions")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

##
import shapiq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def predict_proba_positive(X_data):
    return clf_svm.predict_proba(X_data)[:, 1]

feature_names = X.columns.tolist()

# Sélectionner 200 instances aléatoires du test set
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=200, replace=False)
X_sample = X_test[sample_indices]

# ─────────────────────────────────────────────
# 1. SHAP-IQ — Shapley Values (SV) Global — SVM
# ─────────────────────────────────────────────
explainer_sv = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="SV",
    max_order=1
)

sv_list = []
for i in range(len(X_sample)):
    sv = explainer_sv.explain(X_sample[i], budget=256)
    sv_array = np.array([sv.interactions.get((j,), 0.0) for j in range(X_sample.shape[1])])
    sv_list.append(sv_array)

sv_matrix = np.array(sv_list)
global_sv = pd.Series(
    np.abs(sv_matrix).mean(axis=0),
    index=feature_names
).sort_values(ascending=False)

print("=== Importance Globale — Shapley Values SVM (200 instances) ===")
print(global_sv)

plt.figure(figsize=(12, 6))
global_sv.head(20).plot(kind='bar', color='steelblue')
plt.title("Importance Globale des Features — Shapley Values (SVM) — 200 instances")
plt.ylabel("Valeur SHAP moyenne (|SV|)")
plt.xlabel("Features")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 2. SHAP-IQ — Interactions (k-SII) Global — SVM
# max_order non spécifié → shapiq détecte automatiquement
# toutes les interactions existantes
# ─────────────────────────────────────────────
explainer_inter = shapiq.TabularExplainer(
    model=predict_proba_positive,
    data=X_train_resampled,
    index="k-SII"
    # max_order non spécifié → shapiq décide automatiquement
)

inter_list = []
inter_labels = None

for i in range(len(X_sample)):
    inter = explainer_inter.explain(X_sample[i], budget=256)

    all_keys = list(inter.interactions.keys())
    all_values = [inter.interactions[k] for k in all_keys]

    # Construire les labels lisibles
    labels = []
    for key in all_keys:
        if len(key) == 1:
            labels.append(feature_names[key[0]])
        else:
            labels.append(" x ".join([feature_names[k] for k in key]))

    if inter_labels is None:
        inter_labels = labels

    inter_list.append(all_values)

# Moyenne des valeurs absolues — importance globale
inter_matrix = np.array(inter_list)
global_inter = pd.Series(
    np.abs(inter_matrix).mean(axis=0),
    index=inter_labels
).sort_values(ascending=False)

print("\n=== Importance Globale — Interactions SHAP-IQ k-SII SVM (200 instances) ===")
print(global_inter.head(20))

plt.figure(figsize=(12, 6))
global_inter.head(20).plot(kind='bar', color='red')
plt.title("Top 20 Interactions Globales — SHAP-IQ k-SII (SVM) — 200 instances")
plt.ylabel("Valeur d'interaction moyenne (|k-SII|)")
plt.xlabel("Interactions")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

