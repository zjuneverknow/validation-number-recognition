import random
import string
from captcha.image import ImageCaptcha


def random_number_list_generate(size=4):
    number_list = []
    for i in range(size):
        c = random.choice(string.digits)
        number_list.append(c)
    return number_list

def captcha_generate(number_list, m):
    generator = ImageCaptcha()
    number_str = ''.join(number_list)
    generator.write(number_str, "./data/image/"+'%.4d'%m+'.jpg')
    with open("./data/label.txt","a") as f:
        f.write(number_str)
        f.writelines("\n")


for i in range(2000):
    n_list = captcha_generate(random_number_list_generate(),i)




