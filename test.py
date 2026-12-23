import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
with open('rules.txt', "r", encoding='utf-8') as files:
    rules = files.read()


variable = [
    part.strip()
    for part in rules.split('\n\n')
    if part.strip()

]

vectorizes = TfidfVectorizer()

base_of_rules = vectorizes.fit_transform(variable)

def sear_rules(quest):
    quest_of_vector = vectorizes.transform([quest])
    similitares = cosine_similarity(
        quest_of_vector,
        base_of_rules
    )[0]
    bs_index = similitares.argmax()

    return variable[bs_index]


result = sear_rules("Иксбокс что такое")
print(result)