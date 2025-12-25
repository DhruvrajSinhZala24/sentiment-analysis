# Sentiment Analysis using Machine Learning

This project implements an end-to-end **Sentiment Analysis** system to classify movie reviews as **positive** or **negative** using classical Machine Learning and Natural Language Processing techniques.

The model is trained on the **IMDb 50K Movie Reviews dataset** and achieves close to **90% accuracy**, making it a strong and reliable NLP baseline.

---

## 🚀 Project Overview

- **Problem Type:** Binary Text Classification
- **Domain:** Natural Language Processing (NLP)
- **Dataset:** IMDb Movie Reviews (50,000 samples)
- **Approach:** TF-IDF + Linear Support Vector Machine (SVM)

---

## 🧠 Machine Learning Pipeline

1. Data loading and inspection  
2. Text preprocessing (HTML removal, normalization, cleaning)  
3. Label encoding (positive → 1, negative → 0)  
4. Train-test split with class stratification  
5. TF-IDF vectorization (unigrams + bigrams)  
6. Model training using Linear SVM  
7. Model evaluation (Accuracy, Precision, Recall, F1-score)  
8. Real-world sentiment prediction on unseen text  

---

## 📊 Model Performance

- **Accuracy:** ~89.8%
- **Precision:** Balanced across classes
- **Recall:** Balanced across classes
- **F1-score:** ~0.90

The model shows strong generalization and no class bias.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Regular Expressions (re)

---

## 🧪 Example Prediction
Review: This movie was absolutely fantastic, I loved every minute of it
Sentiment: Positive

Review: The film was boring and a complete waste of time
Sentiment: Negative

---

## 📌 Future Improvements

- Save and load trained model

- Compare with Naive Bayes and Logistic Regression

- Deep Learning version using LSTM or BERT

- Deploy as a web application using Flask or Django