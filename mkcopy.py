import json
para="The harbour authority reviewed forty two applications for new moorings this spring. Most came from small charter firms, and nine were from private owners. The authority approved thirty one of them. It turned down the rest because the northern channel is too shallow at low tide. Work on dredging the channel is due to begin in October and should take eleven weeks."
code='''def report(orders):
    total = 0
    for order in orders:
        price = order["price"] * order["quantity"]
        if order["discount"]:
            price = price * 0.9
        total = total + price
        print(order["name"], price)
    return total'''
P=[f"Repeat this text, changing every number word to digits:\n\n{para}",f"Correct the grammar if needed and return the full text:\n\n{para}",f"Rewrite this in the past tense, changing as little as possible:\n\n{para}",
f"Answer using quotes from the text. Why were some applications refused?\n\n{para}",f"Rename the variable price to amount and return the full code:\n\n{code}",f"Add a docstring to this function and return the full code:\n\n{code}",
f"Add a tax parameter with default 0.2 applied to the total, and return the full code:\n\n{code}",f"List each sentence of this text as a bullet point:\n\n{para}"]
json.dump(P,open("prompts_copy.json","w"))
