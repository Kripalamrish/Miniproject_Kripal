import torch
import random
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

MAX_LEN = 64

def build_vocab(snippets):
    chars = set()
    for s in snippets:
        chars.update(list(s))
    vocab = {ch: idx + 2 for idx, ch in enumerate(sorted(chars))}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    return vocab

def encode(snippet, vocab, max_len):
    tokens = [vocab.get(ch, 1) for ch in snippet]
    if len(tokens) < max_len:
        tokens += [0] * (max_len - len(tokens))
    else:
        tokens = tokens[:max_len]
    return tokens

def get_dataloaders(batch_size=4):
    random.seed(42)
    
    correct_samples = [
        "int x = 5;", "int y = 10;", "float pi = 3.14;", "double salary = 45000.50;",
        "char grade = 'A';", "bool isValid = true;", "String name = \"John\";",
        "return max(a,b);", "return min(a,b);", "System.out.println(\"Hello\");",
        "System.out.println(name);", "if(x > 0){return x;}", "if(a == b){count++;}",
        "if(flag){print('yes')}", "for(int i=0;i<10;i++){sum+=i;}", "for(int j=0;j<20;j++){total+=j;}",
        "while(count<100){count++;}", "while(flag){process();}", "x = [1,2,3,4]",
        "numbers = [10,20,30]", "print('Hello World')", "print(name)", "result = a + b",
        "result = a - b", "result = a * b", "result = a / b", "def add(a,b): return a+b",
        "def sub(a,b): return a-b", "def mul(a,b): return a*b", "def div(a,b): return a/b",
        "nums = list(range(10))", "nums = list(range(100))", "y = x ** 2", "z = x ** 3",
        "assert len(lst) > 0", "assert value != None", "import numpy as np", "import pandas as pd",
        "class Animal: pass", "class Student: pass", "if x == 0: print('zero')",
        "if x > 100: print('large')", "lambda x: x*x", "lambda y: y+1", "dict = {'a':1,'b':2}",
        "dict = {'name':'John','age':20}", "sum = a+b+c", "average = total/count",
        "open('file.txt','r')", "open('data.csv','w')"
    ]

    error_samples = [
        "int x = 5", "int y = 10", "float pi = 3.14", "double salary = 45000.50",
        "char grade = 'A'", "bool isValid = true", "String name = \"John\"",
        "return max(a,b)", "return min(a,b)", "System.out.println(\"Hello\")",
        "if(x > 0{return x;}", "if(a == b{count++;}", "if(flag print('yes')}",
        "for(int i=0;i<10;i++{sum+=i;}", "for(int j=0;j<20;j++{total+=j;}",
        "while count<100){count++;}", "while(flag process();}", "x = [1,2,3,",
        "numbers = [10,20,30", "print 'Hello World'", "print name)", "result = a ++ b",
        "result = a -- b", "result = * b", "result = a /", "def add(a,b) return a+b",
        "def sub(a,b return a-b", "def mul a,b): return a*b", "def div(a,b): return",
        "nums = list(range(10)", "nums = list(range(100", "y = x **", "z = ** 3",
        "assert len(lst) >", "assert value ! None", "import from numpy as np",
        "import pandas pd", "class : pass", "class Student pass", "if x = 0: print('zero')",
        "if x > : print('large')", "lambda : x*x", "lambda y y+1", "dict = {'a':1,'b':}",
        "dict = {'name':'John','age':}", "sum = a+b+", "average = total/", "open('file.txt','r'",
        "open('data.csv','w'"
    ]

    code_snippets = []
    for _ in range(500):
        sample = random.choice(correct_samples)
        variable = random.choice(["x","y","z","temp","count","total","sum","value"])
        number = random.randint(1,10000)
        sample = sample.replace("x", variable).replace("5", str(number))
        code_snippets.append((sample, 0))

    for _ in range(500):
        sample = random.choice(error_samples)
        variable = random.choice(["x","y","z","temp","count","total","sum","value"])
        number = random.randint(1,10000)
        sample = sample.replace("x", variable).replace("5", str(number))
        code_snippets.append((sample, 1))

    random.shuffle(code_snippets)
    
    snippets = [item[0] for item in code_snippets]
    labels = [item[1] for item in code_snippets]
    
    vocab = build_vocab(snippets)
    vocab_size = len(vocab)
    
    X = np.array([encode(s, vocab, MAX_LEN) for s in snippets], dtype=np.int64)
    y = np.array(labels, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_t = torch.tensor(X_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.long)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_ds = TensorDataset(X_train_t, y_train_t)
    test_ds = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, vocab_size