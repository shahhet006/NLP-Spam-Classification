# SMS Spam Classification using Natural Language Processing

## Project Overview

This project implements a machine learning-based spam classification system that automatically identifies spam messages from legitimate ones (ham) using Natural Language Processing techniques. The model analyzes SMS text messages and classifies them with high accuracy using ensemble learning methods.

## Dataset

The project uses the SMS Spam Collection Dataset, which contains labeled SMS messages classified as either "spam" or "ham" (legitimate messages). The dataset is loaded with ISO-8859-1 encoding to handle special characters properly.

## Libraries and Technologies Used

### Core Libraries

- **NumPy**: Numerical computing and array operations
- **Pandas**: Data manipulation and analysis, used for loading and exploring the dataset
- **Scikit-learn**: Machine learning algorithms and model evaluation tools
- **NLTK (Natural Language Toolkit)**: Natural language processing operations including tokenization, stemming, and stopword removal

### Specific Modules

- **sklearn.preprocessing.LabelEncoder**: Converting categorical labels (spam/ham) to binary format (1/0)
- **sklearn.model_selection**: Splitting data into training and testing sets
- **nltk.corpus.stopwords**: Removing common English words that don't add meaning
- **nltk.PorterStemmer**: Reducing words to their root form
- **nltk.tokenize.word_tokenize**: Breaking text into individual words
- **nltk.FreqDist**: Analyzing word frequency distributions

## Natural Language Processing Pipeline

### 1. Text Preprocessing

The raw text messages undergo extensive cleaning and normalization:

- **Pattern Replacement**: Email addresses, URLs, phone numbers, and monetary symbols are replaced with standardized tokens (e.g., 'emailaddr', 'webaddress', 'moneysymb')
- **Number Normalization**: All numeric values are replaced with 'num' token
- **Punctuation Removal**: Special characters are removed to focus on word content
- **Whitespace Normalization**: Multiple spaces are collapsed into single spaces
- **Lowercasing**: All text is converted to lowercase for consistency

### 2. Stopword Removal

Common English words (like "the", "is", "at", "which") that appear frequently but carry little semantic meaning are filtered out using NLTK's stopwords corpus. This reduces noise and focuses on meaningful content words.

### 3. Stemming

Using Porter Stemmer algorithm, words are reduced to their root forms. For example:
- "running" → "run"
- "happily" → "happi"
- "classification" → "classif"

This helps the model recognize that different forms of the same word carry similar meaning.

### 4. Feature Engineering with Bag-of-Words

The project implements a Bag-of-Words model:

1. **Tokenization**: All processed messages are broken into individual words
2. **Frequency Analysis**: NLTK's FreqDist identifies the most common words across all messages
3. **Feature Selection**: The 1,500 most frequent words are selected as features
4. **Feature Extraction**: Each message is converted into a feature vector indicating presence/absence of these 1,500 words

This transforms unstructured text into structured numerical data that machine learning algorithms can process.

## Machine Learning Models

### Individual Classifiers Tested

1. **Support Vector Classifier (SVC)** with linear kernel
2. **K-Nearest Neighbors (KNN)**
3. **Decision Tree Classifier**
4. **Random Forest Classifier**
5. **Logistic Regression**

### Ensemble Method

A **Voting Classifier** combines all models using hard voting (majority vote) to leverage the strengths of multiple algorithms and improve overall prediction accuracy.

## Model Evaluation

The model's performance is evaluated using:
- **Accuracy Score**: Overall percentage of correct predictions
- **Classification Report**: Precision, recall, and F1-score for both classes
- **Confusion Matrix**: Detailed breakdown of true positives, true negatives, false positives, and false negatives

The training/testing split is 75/25 with a fixed random seed for reproducibility.

## Industry Applications

### 1. **Telecommunications**
- Mobile carriers can automatically filter spam SMS messages before they reach customers
- Reduces network congestion from bulk spam messages
- Improves customer experience and satisfaction

### 2. **Email Service Providers**
- Similar techniques can be adapted for email spam filtering
- Services like Gmail, Outlook, and Yahoo Mail use advanced versions of these methods
- Protects users from phishing attempts and malicious content

### 3. **Social Media Platforms**
- Detecting spam comments, messages, and posts
- Identifying bot accounts spreading spam content
- Maintaining platform quality and user trust

### 4. **Customer Service**
- Filtering spam from legitimate customer inquiries
- Prioritizing important messages in helpdesk systems
- Routing messages to appropriate departments

### 5. **E-commerce**
- Filtering spam reviews and fake testimonials
- Detecting fraudulent seller communications
- Protecting marketplace integrity

### 6. **Financial Services**
- Identifying phishing attempts and fraudulent messages
- Protecting customers from financial scams
- Regulatory compliance for message monitoring

### 7. **Marketing Analytics**
- Distinguishing genuine customer feedback from spam
- Cleaning datasets for sentiment analysis
- Improving campaign targeting accuracy

## How to Run

1. Install required dependencies:
```bash
pip install numpy pandas scikit-learn nltk
```

2. Download NLTK data:
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

3. Place the SMS Spam Collection Dataset in the appropriate directory

4. Run the Jupyter notebook cells sequentially

## Results

The ensemble voting classifier achieves high accuracy in distinguishing spam from legitimate messages, with detailed performance metrics available in the confusion matrix and classification report.

## Future Improvements

- Implement deep learning models (LSTM, BERT) for better context understanding
- Add real-time classification capability
- Expand to multilingual spam detection
- Incorporate user feedback for continuous model improvement
- Deploy as a web API for production use

## Conclusion

This project demonstrates the power of combining traditional NLP techniques with machine learning to solve practical text classification problems. The modular approach allows for easy experimentation with different preprocessing steps and algorithms, making it an excellent foundation for more advanced spam detection systems.
