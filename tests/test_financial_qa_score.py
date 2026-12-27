from sft.tasks.financial_qa.score import correct, rounding_places

assert rounding_places("What is the ratio? Answer to two decimal places.") == 2
assert rounding_places("Answer to a single decimal place.") == 1
assert rounding_places("What is the change? Answer to the nearest integer.") == 0
assert rounding_places("Give the answer to the nearest cent.") == 2
assert rounding_places("No rounding instruction.") is None
assert correct(0.84, 0.8373, "Answer to two decimal places.")
assert correct(40, 40.264, "Answer to the nearest integer.")
assert not correct(0.84, 0.8373, None)
assert rounding_places("Answer to the closest dollar.") == 0
assert rounding_places("rounded to the nearest whole dollar.") == 0
assert rounding_places("Answer to the closest cent.") == 2
assert rounding_places("Answer in billions of dollars, rounded to the nearest billion.") == 0
assert rounding_places("Provide your answer in dollars as an integer value.") == 0
assert rounding_places("Answer in euros, rounding to the nearest euro.") == 0
assert rounding_places("Answer in dollars, without any rounding.") is None
