# Python basics

Python lists are mutable ordered collections. You can append items with the append method and remove them with remove or pop.

Tuples are immutable sequences. Once a tuple is created its elements cannot be changed, which makes tuples hashable when they contain only hashable items.

A dictionary maps keys to values. Dictionaries preserve insertion order since Python 3.7 and lookups run in average constant time.

The global interpreter lock, or GIL, allows only one thread to execute Python bytecode at a time in CPython. CPU-bound work should use multiprocessing, while I/O-bound work can use threads or asyncio.
