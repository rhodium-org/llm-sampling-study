import json
topics="gravity,volcanoes,chess,the Roman Empire,coffee,electric cars,the human heart,recursion in programming,Shakespeare,interest rates,honey bees,the French Revolution,solar panels,jazz music,DNA,contract law,football,black holes,gardening,public speaking".split(",")
forms=["Explain {} in simple terms.","List five facts about {}.","Write a short paragraph for a newsletter about {}."]
print(json.dumps([forms[(i+j)%3].format(t) for i,t in enumerate(topics) for j in range(3)]))
