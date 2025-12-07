#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import pandas as pd
import string
import re
import math
import os
import pickle
from collections import defaultdict, Counter
from datetime import datetime
from tabulate import tabulate


# In[13]:


DATA_PATH = "C:/Users/lenovo/Downloads/archive"
INDEX_PATH = "indexes"
STOPWORDS = set(['a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'by', 
                 'for', 'from', 'has', 'have', 'he', 'in', 'is', 'it', 'its', 
                 'of', 'on', 'or', 'that', 'the', 'to', 'was', 'were', 'which', 
                 'will', 'with'])


# In[14]:


def load_cisi_file(filepath, fields):
    """Generic parser for CISI files"""
    with open(filepath, "r") as f:
        text = f.read().replace("\n", " ")
    
    entries = re.split(r"\.I ", text)[1:]
    data = {}
    
    for entry in entries:
        parts = re.split(r"(\.[A-Z] )", entry)
        item_id = int(parts[0].strip())
        content = "".join(parts[1:])
        
        data[item_id] = {}
        for marker, key in fields.items():
            match = re.search(rf"{marker} (.*?)(\.[A-Z] |$)", content)
            data[item_id][key] = match.group(1).strip() if match else ""
    
    return data

def load_documents(path):
    """Load document collection"""
    doc_data = load_cisi_file(
        os.path.join(path, "CISI.ALL"),
        {r"\.T": "title", r"\.A": "author", r"\.W": "abstract"}
    )
    # Combine title and abstract
    for doc_id in doc_data:
        doc_data[doc_id]['text'] = doc_data[doc_id]['title'] + " " + doc_data[doc_id]['abstract']
    return doc_data

def load_queries(path):
    """Load query collection"""
    qry_data = load_cisi_file(
        os.path.join(path, "CISI.QRY"),
        {r"\.W": "text", r"\.T": "title"}
    )
    # Use abstract or title
    for qid in qry_data:
        if not qry_data[qid]['text']:
            qry_data[qid]['text'] = qry_data[qid]['title']
    return qry_data


# In[15]:


def stem_word(word):
    """Simple stemming rules"""
    if word.endswith("ies"): return word[:-3] + "y"
    if word.endswith("es"): return word[:-2]
    if word.endswith("s"): return word[:-1]
    if word.endswith("ing"): return word[:-3]
    if word.endswith("ed"): return word[:-2]
    if word.endswith("ly"): return word[:-2]
    return word

def preprocess(text, stopwords=STOPWORDS):
    """Tokenize, clean, and stem text"""
    # Tokenize and lowercase
    tokens = text.lower().split()
    # Remove punctuation
    tokens = ["".join(c for c in t if c not in string.punctuation) for t in tokens]
    # Remove stopwords and empty tokens
    tokens = [t for t in tokens if t and t not in stopwords]
    # Stem
    tokens = [stem_word(t) for t in tokens]
    return tokens


# In[16]:


class Indexer:
    """Build and manage inverted index"""
    
    def __init__(self):
        self.inverted_index = defaultdict(list)
        self.doc_tokens = {}
        self.doc_lengths = {}
        self.vocabulary = set()
        self.doc_freq = Counter()
        self.collection_freq = Counter()
        self.num_docs = 0
        self.avg_doc_length = 0
    
    def build(self, documents):
        """Build index from documents"""
        print("Building index...")
        
        for doc_id, doc in documents.items():
            tokens = preprocess(doc['text'])
            self.doc_tokens[doc_id] = tokens
            self.doc_lengths[doc_id] = len(tokens)
            
            for pos, term in enumerate(tokens):
                self.vocabulary.add(term)
                self.inverted_index[term].append((doc_id, pos))
                self.collection_freq[term] += 1
        
        # Calculate document frequency
        for term, postings in self.inverted_index.items():
            self.doc_freq[term] = len(set(doc_id for doc_id, _ in postings))
        
        self.num_docs = len(documents)
        self.avg_doc_length = np.mean(list(self.doc_lengths.values()))
        
        print(f"✓ Indexed {self.num_docs} documents, {len(self.vocabulary)} terms")
    
    def save(self, filepath):
        """Save index to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.__dict__, f)
        print(f"✓ Index saved to {filepath}")
    
    def load(self, filepath):
        """Load index from disk"""
        with open(filepath, 'rb') as f:
            self.__dict__.update(pickle.load(f))
        print(f"✓ Index loaded from {filepath}")


# In[17]:


class BooleanModel:
    """Boolean retrieval (OR operation)"""
    
    def __init__(self, indexer):
        self.indexer = indexer
    
    def search(self, query, top_k=10):
        query_terms = set(preprocess(query))
        if not query_terms:
            return []
        
        results = []
        for doc_id, doc_tokens in self.indexer.doc_tokens.items():
            doc_terms = set(doc_tokens)
            if query_terms & doc_terms:
                score = len(query_terms & doc_terms) / len(query_terms)
                results.append((doc_id, score))
        
        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

class VectorSpaceModel:
    """TF-IDF Vector Space Model"""
    
    def __init__(self, indexer):
        self.indexer = indexer
        # Pre-compute IDF
        self.idf = {
            term: math.log(indexer.num_docs / (indexer.doc_freq[term] + 1e-8))
            for term in indexer.vocabulary
        }
    
    def _get_vector(self, tokens):
        """Compute TF-IDF vector"""
        tf = Counter(tokens)
        return {term: count * self.idf.get(term, 0) for term, count in tf.items()}
    
    def _cosine_sim(self, vec1, vec2):
        """Cosine similarity"""
        dot = sum(vec1.get(t, 0) * vec2.get(t, 0) for t in set(vec1) | set(vec2))
        mag1 = math.sqrt(sum(v**2 for v in vec1.values()))
        mag2 = math.sqrt(sum(v**2 for v in vec2.values()))
        return dot / (mag1 * mag2 + 1e-8)
    
    def search(self, query, top_k=10):
        query_tokens = preprocess(query)
        if not query_tokens:
            return []
        
        query_vec = self._get_vector(query_tokens)
        results = []
        
        for doc_id, doc_tokens in self.indexer.doc_tokens.items():
            doc_vec = self._get_vector(doc_tokens)
            score = self._cosine_sim(query_vec, doc_vec)
            if score > 0:
                results.append((doc_id, score))
        
        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

class BM25Model:
    """BM25 probabilistic model"""
    
    def __init__(self, indexer, k1=1.2, b=0.75):
        self.indexer = indexer
        self.k1 = k1
        self.b = b
        # Pre-compute IDF
        N = indexer.num_docs
        self.idf = {
            term: math.log((N - indexer.doc_freq[term] + 0.5) / (indexer.doc_freq[term] + 0.5) + 1)
            for term in indexer.vocabulary
        }
    
    def search(self, query, top_k=10):
        query_terms = preprocess(query)
        if not query_terms:
            return []
        
        results = []
        avgdl = self.indexer.avg_doc_length
        
        for doc_id, doc_tokens in self.indexer.doc_tokens.items():
            doc_len = len(doc_tokens)
            tf = Counter(doc_tokens)
            score = 0.0
            
            for term in query_terms:
                if term in tf:
                    term_tf = tf[term]
                    idf = self.idf.get(term, 0)
                    numerator = term_tf * (self.k1 + 1)
                    denominator = term_tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
                    score += idf * (numerator / denominator)
            
            if score > 0:
                results.append((doc_id, score))
        
        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

class LanguageModel:
    """Language Model with Dirichlet smoothing"""
    
    def __init__(self, indexer, mu=1000):
        self.indexer = indexer
        self.mu = mu
        self.total_terms = sum(indexer.collection_freq.values())
    
    def search(self, query, top_k=10):
        query_terms = preprocess(query)
        if not query_terms:
            return []
        
        results = []
        
        for doc_id, doc_tokens in self.indexer.doc_tokens.items():
            doc_len = len(doc_tokens)
            if doc_len == 0:
                continue
            
            tf = Counter(doc_tokens)
            score = 0.0
            
            for term in query_terms:
                term_tf = tf.get(term, 0)
                p_collection = self.indexer.collection_freq.get(term, 0) / self.total_terms
                p_doc = (term_tf + self.mu * p_collection) / (doc_len + self.mu)
                score += math.log(p_doc + 1e-10)
            
            results.append((doc_id, score))
        
        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]


# In[18]:


class IRSystem:
    """Main Information Retrieval System"""
    
    def __init__(self, data_path=DATA_PATH):
        self.data_path = data_path
        self.documents = None
        self.queries = None
        self.indexer = Indexer()
        self.models = {}
    
    def initialize(self, rebuild_index=False):
        """Load data and build/load index"""
        print("\n" + "="*70)
        print(" " * 20 + "IR SYSTEM INITIALIZED")
        print("="*70)
        
        # Load documents and queries
        print("Loading documents...")
        self.documents = load_documents(self.data_path)
        print(f"✓ Loaded {len(self.documents)} documents")
        
        print("Loading queries...")
        self.queries = load_queries(self.data_path)
        print(f"✓ Loaded {len(self.queries)} queries")
        
        # Build or load index
        index_file = os.path.join(INDEX_PATH, "index.pkl")
        if rebuild_index or not os.path.exists(index_file):
            self.indexer.build(self.documents)
            self.indexer.save(index_file)
        else:
            self.indexer.load(index_file)
        
        # Initialize models
        self.models = {
            'boolean': BooleanModel(self.indexer),
            'vsm': VectorSpaceModel(self.indexer),
            'bm25': BM25Model(self.indexer),
            'lm': LanguageModel(self.indexer)
        }
        
        print("\n✓ System ready!")
        print("="*70)
    
    def search(self, query, model='bm25', top_k=10):
        """Search using specified model"""
        if model not in self.models:
            raise ValueError(f"Unknown model: {model}. Use: {list(self.models.keys())}")
        return self.models[model].search(query, top_k)
    
    def show_results(self, query, model='bm25', top_k=5):
        """Display search results"""
        print("\n" + "="*70)
        print(f"Query: {query}")
        print(f"Model: {model.upper()}")
        print("="*70)
        
        results = self.search(query, model, top_k)
        
        if not results:
            print("\n⚠ No results found")
            return
        
        print(f"\nTop {len(results)} Results:\n")
        for rank, (doc_id, score) in enumerate(results, 1):
            doc = self.documents[doc_id]
            print(f"{rank}. Document #{doc_id} (Score: {score:.4f})")
            print(f"   Title: {doc['title'][:80]}")
            if doc['author']:
                print(f"   Author: {doc['author'][:60]}")
            print(f"   Abstract: {doc['abstract'][:150]}...")
            print()
    
    def compare_models(self, query, top_k=3):
        """Compare all models side-by-side"""
        print("\n" + "="*70)
        print(f"Model Comparison: {query}")
        print("="*70)
        
        for model_name in ['boolean', 'vsm', 'bm25', 'lm']:
            print(f"\n{model_name.upper()}:")
            results = self.search(query, model_name, top_k)
            
            if results:
                for rank, (doc_id, score) in enumerate(results, 1):
                    title = self.documents[doc_id]['title'][:50]
                    print(f"  {rank}. [Doc {doc_id}] {score:.4f} - {title}...")
            else:
                print("  No results")
        
        print("\n" + "="*70)
    
    def show_stats(self):
        """Display system statistics"""
        print("\n" + "="*70)
        print(" " * 22 + "SYSTEM STATISTICS")
        print("="*70)
        print(f"\n📚 Documents: {len(self.documents)}")
        print(f"📝 Queries: {len(self.queries)}")
        print(f"📖 Vocabulary: {len(self.indexer.vocabulary)} terms")
        print(f"📊 Avg Doc Length: {self.indexer.avg_doc_length:.2f} terms")
        print(f"🔍 Models: {', '.join(self.models.keys()).upper()}")
        print("="*70)


# In[19]:


if __name__ == "__main__":
    # Create and initialize system
    system = IRSystem()
    system.initialize(rebuild_index=True)
    
    # Show statistics
    system.show_stats()
    
    # Demo searches
    print("\n" + "="*70)
    print(" " * 24 + "DEMO SEARCHES")
    print("="*70)
    
    queries = [
        "information retrieval systems",
        "computer programming",
        "database management"
    ]
    
    for query in queries:
        system.show_results(query, model='bm25', top_k=3)
    
    # Compare models
    system.compare_models("information retrieval", top_k=3)
    
    print("\n" + "="*70)
    print(" " * 25 + "SYSTEM READY")
    print("="*70)
    print("\n💡 Usage:")
    print("   results = system.search('query text', model='bm25', top_k=10)")
    print("   system.show_results('query text', model='vsm')")
    print("   system.compare_models('query text')")
    print("="*70)


# In[ ]:




