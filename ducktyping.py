class Dog:
    def walk(self):
        print('dog walking')
class Cat:
    def walk(self):
        print('cat walking')
class Parrot:
        #  def walk(self):
        #     print('parrot walking')
        pass
l=[Cat(),Dog(),Parrot()]
def f(self):
     self.walk()

for i in l:
     if hasattr(i,'walk'):
          f(i)