import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data= pd.read_csv("reviews.csv")

x= data["review"]
y= data["sentiment"]

vectorizer= CountVectorizer()
x_vectorized= vectorizer.fit_transform(x)

x_train, x_test, y_train, y_test= train_test_split(
    x_vectorized,y,test_size=0.4,random_state=44
)

model=MultinomialNB()
model.fit(x_train,y_train)

sample=["The teacher explains concepts clearly"]
sample_vector = vectorizer.transform(sample)

prediction= model.predict(sample_vector)

print("Reviews:",sample[0])
print("Predicted Sentiment:",prediction[0])