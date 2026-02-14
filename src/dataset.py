import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_word= set(stopwords.words("english"))

def clean_text(text):
    text= text.lower()                                                          #converts to lowercase
    text= re.sub(r"http\S+|www\S+", "", text)                                   #remove url
    text= text.translate(str.maketrans("","",string.punctuation))               #remove punctuation
    tokens = word_tokenize(text)                                                #tokenzie
    Token_cleaned = [ word for word in tokens if word not in stop_word]         #remove stopword
    return " ".join(Token_cleaned)

if __name__== "__main__":
    sample_text= "Wow nice movie"
    print("origanl:",sample_text)
    print("cleaned:", clean_text(sample_text))
