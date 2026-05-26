import math
import re
from collections import Counter

# Default catalog of songs (study-friendly)
DEFAULT_CATALOG = [
    {
        'title': 'Weightless',
        'artist': 'Marconi Union',
        'tags': ['ambient', 'calm', 'slow', 'instrumental'],
        'mood': 'calm',
        'genre': 'ambient',
        'energy': 2,
        'acousticness': 0.9
    },
    {
        'title': 'Clair de Lune',
        'artist': 'Claude Debussy',
        'tags': ['classical', 'piano', 'peaceful', 'instrumental'],
        'mood': 'calm',
        'genre': 'classical',
        'energy': 1,
        'acousticness': 1.0
    },
    {
        'title': 'Bloom',
        'artist': 'Odesza',
        'tags': ['electronic', 'upbeat', 'chill', 'indie'],
        'mood': 'upbeat',
        'genre': 'electronic',
        'energy': 7,
        'acousticness': 0.3
    },
    {
        'title': 'Sunset Lover',
        'artist': 'Petit Biscuit',
        'tags': ['electronic', 'chill', 'melodic', 'dreamy'],
        'mood': 'chill',
        'genre': 'electronic',
        'energy': 4,
        'acousticness': 0.5
    },
    {
        'title': 'In the Waiting Line',
        'artist': 'Zero 7',
        'tags': ['trip-hop', 'downtempo', 'soulful', 'chill'],
        'mood': 'chill',
        'genre': 'electronic',
        'energy': 3,
        'acousticness': 0.6
    },
    {
        'title': 'River Flows in You',
        'artist': 'Yiruma',
        'tags': ['piano', 'classical', 'peaceful', 'instrumental'],
        'mood': 'calm',
        'genre': 'classical',
        'energy': 1,
        'acousticness': 1.0
    },
    {
        'title': 'Breathe',
        'artist': 'Telepopmusik',
        'tags': ['electronic', 'downtempo', 'chill', 'vocals'],
        'mood': 'chill',
        'genre': 'electronic',
        'energy': 3,
        'acousticness': 0.4
    },
    {
        'title': 'Night Owl',
        'artist': 'Galimatias',
        'tags': ['lofi', 'hip-hop', 'chill', 'instrumental'],
        'mood': 'focused',
        'genre': 'lo-fi',
        'energy': 5,
        'acousticness': 0.7
    },
    {
        'title': 'The Less I Know The Better',
        'artist': 'Tame Impala',
        'tags': ['psychedelic', 'pop', 'upbeat', 'indie'],
        'mood': 'upbeat',
        'genre': 'pop',
        'energy': 8,
        'acousticness': 0.2
    },
    {
        'title': 'Electric Feel',
        'artist': 'MGMT',
        'tags': ['pop', 'electronic', 'funky', 'upbeat'],
        'mood': 'energetic',
        'genre': 'pop',
        'energy': 9,
        'acousticness': 0.1
    },
    {
        'title': 'Holocene',
        'artist': 'Bon Iver',
        'tags': ['folk', 'indie', 'acoustic', 'emotional'],
        'mood': 'melancholic',
        'genre': 'acoustic',
        'energy': 3,
        'acousticness': 0.9
    },
    {
        'title': 'Re: Stacks',
        'artist': 'Bon Iver',
        'tags': ['folk', 'acoustic', 'sad', 'slow'],
        'mood': 'melancholic',
        'genre': 'acoustic',
        'energy': 2,
        'acousticness': 1.0
    },
    {
        'title': 'Gymnopedie No.1',
        'artist': 'Erik Satie',
        'tags': ['classical', 'piano', 'minimalist', 'peaceful'],
        'mood': 'calm',
        'genre': 'classical',
        'energy': 1,
        'acousticness': 1.0
    },
    {
        'title': 'Stay',
        'artist': 'Rihanna (acoustic cover)',
        'tags': ['pop', 'acoustic', 'emotional', 'ballad'],
        'mood': 'melancholic',
        'genre': 'acoustic',
        'energy': 3,
        'acousticness': 0.9
    },
    {
        'title': 'Opus',
        'artist': 'Eric Prydz',
        'tags': ['progressive', 'electronic', 'epic', 'instrumental'],
        'mood': 'focused',
        'genre': 'electronic',
        'energy': 6,
        'acousticness': 0.2
    },
]


def tokenize(text):
    """Simple tokenizer: lower case, split on non-alphanumeric."""
    return re.findall(r'\w+', text.lower())


def compute_tf(text):
    tokens = tokenize(text)
    total = len(tokens)
    if total == 0:
        return {}
    counts = Counter(tokens)
    return {word: count / total for word, count in counts.items()}


def compute_idf(docs):
    """Compute IDF for each word across all docs."""
    n_docs = len(docs)
    word_doc_count = Counter()
    for doc in docs:
        unique_words = set(tokenize(doc))
        for word in unique_words:
            word_doc_count[word] += 1
    idf = {}
    for word, count in word_doc_count.items():
        idf[word] = math.log((n_docs + 1) / (count + 1)) + 1
    return idf


def build_tfidf_vectors(doc_texts):
    """Return list of TF-IDF vectors and feature names."""
    docs = doc_texts
    idf = compute_idf(docs)
    # Collect all words that appear
    all_words = sorted(idf.keys())
    vectors = []
    for doc in docs:
        tf = compute_tf(doc)
        vec = [tf.get(word, 0.0) * idf[word] for word in all_words]
        vectors.append(vec)
    return vectors, all_words


def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors."""
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)
