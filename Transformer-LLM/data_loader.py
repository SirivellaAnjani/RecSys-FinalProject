'''
Data loading utilities for INSPIRED dataset
'''
from pathlib import Path
import csv
import pandas as pd
import re
import json
from llama_index.core import Document
try:
    from tqdm.notebook import tqdm
except ImportError:
    from tqdm import tqdm

'''
Functions:
    - Load INSPIRED dataset from TSV 
    - Convert to documents

Args:
    - data_path: Path to the TSV file
    - max_rows: Maximum number of rows to load (None = load all rows)
'''
def load_inspired_dataset(data_path, max_rows=None):

    if not Path(data_path).exists():
        raise FileNotFoundError(f"INSPIRED dataset not found at '{data_path}'.")
    
    df = pd.read_csv(data_path, sep='\t', nrows=max_rows)
    
    documents = []
    skipped_empty = 0
            
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Loading data"):
        try:
            dialog_id = str(row['dialog_id'])
            turn_id = str(row['turn_id'])
            utterance = str(row['text']).strip()
            speaker = str(row['speaker'])
            movie_name = str(row['movies']) if pd.notna(row['movies']) else ''
        except KeyError as e:
            print(f"Missing column: {e}")
            continue
            
        # Skip empty utterances
        if not utterance or utterance == 'nan':
            skipped_empty += 1
            continue
            
        # Create document text
        if speaker == "RECOMMENDER":
            doc_text = f"Recommendation: {utterance}\n"
        else:
            doc_text = f"User preference: {utterance}\n"
        
        if movie_name and movie_name != 'nan' and movie_name != '':
            doc_text += f"Movie mentioned: {movie_name}\n"
        
        # Create metadata
        metadata = {
            "dialog_id": dialog_id,
            "turn_id": turn_id,
            "speaker": speaker,
            "movie_name": movie_name if (movie_name and movie_name != 'nan') else "None"
        }
        
        # Create Document object
        doc = Document(text=doc_text, metadata=metadata)
        documents.append(doc)
    
    print(f"Loaded {len(documents)} turns from INSPIRED dataset")
    if skipped_empty > 0:
        print(f"Skipped {skipped_empty} empty utterances")
    return documents

'''
Functions:
    - Load the unprocessed INSPIRED movie database for reference
Args:
    - dataset_dir: Directory of the TSV file
Returns:
    - Dictionary mapping movieId (index) to movie details
'''
def load_movie_database(self):
    
    preprocessed_dir = self.dataset_dir / "preprocessed"
    
    # Check if preprocessed files exist
    id_to_name_path = preprocessed_dir / "movie_id_to_name.json"
    name_to_id_path = preprocessed_dir / "movie_name_to_id.json"
    index_to_id_path = preprocessed_dir / "index_to_movie_id.json"
    
    if id_to_name_path.exists() and name_to_id_path.exists():
        print("Loading preprocessed movie mappings...")
        
        # Load movie_id_to_name
        with open(id_to_name_path, 'r', encoding='utf-8') as f:
            movie_id_to_name_data = json.load(f)
        
        # Convert string keys to integers for movie_id_to_name
        self.movie_id_to_name = {int(k): v for k, v in movie_id_to_name_data.items()}
        
        # Load movie_name_to_id
        with open(name_to_id_path, 'r', encoding='utf-8') as f:
            self.movie_name_to_id = json.load(f)
        
        # Load index_to_movie_id if exists
        if index_to_id_path.exists():
            with open(index_to_id_path, 'r', encoding='utf-8') as f:
                index_to_movie_id_data = json.load(f)
            self.index_to_movie_id = {int(k): int(v) for k, v in index_to_movie_id_data.items()}
        else:
            # Create identity mapping if file not found
            self.index_to_movie_id = {i: i for i in range(len(self.movie_id_to_name))}
        
        print(f"Loaded {len(self.movie_id_to_name)} movies from preprocessed files")
        print(f"Movie ID range: 0 to {max(self.movie_id_to_name.keys())}")
        
        return self.movie_name_to_id, self.movie_id_to_name
    
    else:
        print("WARNING: Preprocessed files not found at", preprocessed_dir)
        print("Please run notebooks/0-2-Data_Preprocessing.ipynb first")
        print("Falling back to raw database (contains 1,105 duplicates)")
        
        movie_db_path = self.dataset_dir / "raw" / "movie_database.tsv"
        
        if not movie_db_path.exists():
            raise FileNotFoundError(f"Movie database not found at {movie_db_path}")
        
        df = pd.read_csv(movie_db_path, sep='\t', encoding='utf-8')
        
        print(f"Loading {len(df)} movies from raw database...")
        
        movie_name_col = 'title'
        missing_titles = 0
        nan_titles = 0
        valid_movies = 0
        
        for idx, row in df.iterrows():
            movie_name = str(row[movie_name_col])
            
            if pd.isna(row[movie_name_col]):
                missing_titles += 1
                continue
                
            if movie_name == 'nan':
                nan_titles += 1
                continue

            # Store in new naming convention
            self.movie_name_to_id[movie_name] = idx
            self.movie_id_to_name[idx] = movie_name

            # Also store without year for matching
            movie_name_no_year = self.strip_year(movie_name)
            if movie_name_no_year and movie_name_no_year != movie_name:
                self.movie_name_to_id[movie_name_no_year] = idx
                
            valid_movies += 1
        
        # Create identity index mapping for raw data
        self.index_to_movie_id = {i: i for i in range(len(self.movie_id_to_name))}
        
        print(f"Loaded {valid_movies} movies from raw database")
        print(f"WARNING: Raw database contains duplicate movie titles")
        print(f"Only {len(self.movie_id_to_name)} unique IDs created")
        
        return self.movie_name_to_id, self.movie_id_to_name

        
'''
Process the INSPIRED dataset 
'''
class INSPIREDDataProcessor:
    
    def __init__(self, dataset_dir="data"):
        self.dataset_dir = Path(dataset_dir)
        self.movie_id_to_name = {}
        self.movie_name_to_id = {}
        self.index_to_movie_id = {}

    @staticmethod
    def strip_year(movie_name):
        
        if pd.isna(movie_name):
            return None
        
        # Remove (year)
        movie_name = str(movie_name).strip()
        movie_name = re.sub(r'\s*\(\d{4}\)\s*$', '', movie_name)
        return movie_name.strip()
    
    '''
    Load movie database and create mappings
    '''
    def load_movie_database(self):
        
        movie_db_path = self.dataset_dir / "raw" / "movie_database.tsv"
        
        if not movie_db_path.exists():
            raise FileNotFoundError(f"Movie database not found at {movie_db_path}")
        
        # Load with pandas
        df = pd.read_csv(movie_db_path, sep='\t', encoding='utf-8')
        
        print(f"In load_movie_database().\nLoading {len(df)} movies from database...")
        
        movie_name_col = 'title'
        
        # Tracking filtering
        missing_titles = 0
        nan_titles = 0
        
        # PREPROCESSING: Deduplicate movies
        print(f"\n[PREPROCESSING] Deduplicating movies...")
        
        # Store mapping from original database index → deduplicated index
        self.original_to_dedup = {}  # old_idx → new_idx
        
        seen_titles = {}  # title → new_idx
        new_idx = 0
        
        for original_idx, row in df.iterrows():
            movie_name = str(row[movie_name_col])
            
            # Skip invalid entries
            if pd.isna(row[movie_name_col]):
                missing_titles += 1
                continue
                
            if movie_name == 'nan':
                nan_titles += 1
                continue
            
            # Check if we've seen this title before
            if movie_name in seen_titles:
                # Duplicate - map to existing deduplicated index
                existing_dedup_idx = seen_titles[movie_name]
                self.original_to_dedup[original_idx] = existing_dedup_idx
            else:
                # First occurrence - assign new deduplicated index
                seen_titles[movie_name] = new_idx
                self.original_to_dedup[original_idx] = new_idx
                
                # Store in mappings using deduplicated index
                self.movie_name_to_id[movie_name] = new_idx
                self.movie_id_to_name[new_idx] = movie_name
                
                # Also store without year for matching (fallback)
                movie_name_no_year = self.strip_year(movie_name)
                if movie_name_no_year and movie_name_no_year != movie_name:
                    self.movie_name_to_id[movie_name_no_year] = new_idx
                
                new_idx += 1
        
        num_unique = len(seen_titles)
        num_duplicates = len(df) - missing_titles - nan_titles - num_unique
        
        print(f"  Original movies: {len(df)}")
        print(f"  Unique movies: {num_unique}")
        print(f"  Duplicates removed: {num_duplicates}")
        print(f"  Invalid skipped: {missing_titles + nan_titles}")
        print(f"  Compression: {num_duplicates/len(df)*100:.1f}% waste eliminated")
        
        return self.movie_name_to_id, self.movie_id_to_name  

    def get_movie_id(self, movie_name):
    
        if pd.isna(movie_name) or movie_name == '':
            return None
        
        movie_name = str(movie_name).strip()
        
        # Try exact match in movie_name_to_id
        if movie_name in self.movie_name_to_id:
            return self.movie_name_to_id[movie_name]
        
        # Try without year
        movie_name_no_year = self.strip_year(movie_name)
        if movie_name_no_year and movie_name_no_year in self.movie_name_to_id:
            return self.movie_name_to_id[movie_name_no_year]
        
        return None
        
    def remap_original_index(self, original_idx):
        """
        Remap original database index to deduplicated index.
        Useful if you have raw database indices.
        
        Args:
            original_idx: Original index from database (0-17868)
        
        Returns:
            Deduplicated index (0-16763) or None if invalid
        """
        if hasattr(self, 'original_to_dedup'):
            return self.original_to_dedup.get(original_idx, None)
        else:
            # Fallback if preprocessing wasn't run
            return original_idx

    def load_dialogs(self, split="train", max_dialogs=None):
        
        dialog_path = self.dataset_dir / "processed" / f"{split}.tsv"
        
        if not dialog_path.exists():
            raise FileNotFoundError(f"Dialog file not found at {dialog_path}")
        
        df = pd.read_csv(dialog_path, sep='\t')
        
        print(f"Loading dialogs from {split}.tsv")        
        print(f"Total turns in file: {len(df)}")
        print(f"Unique dialogs: {df['dialog_id'].nunique()}")
        
        # Count movie mentions in the data
        movie_mentions = df[df['movies'].notna()]['movies']
        print(f"Total movie mentions: {len(movie_mentions)}")
        print(f"Unique movies mentioned: {movie_mentions.nunique()}")
        
        # Group by dialog_id
        dialogs = []
        dialogs_skipped_no_conv = 0
        dialogs_skipped_no_movies = 0
        total_movie_mentions_processed = 0
        movies_matched = 0
        movies_not_in_db = 0
        
        for dialog_id, group in df.groupby('dialog_id'):
            conversation = []
            recommended_movies = []
            
            for _, row in group.iterrows():
                speaker = row.get('speaker', '')
                utterance = row.get('text', '')
                movie_name = row.get('movies', '')
                
                conversation.append(f"{speaker}: {utterance}")
                
                # Track recommended movies
                if movie_name and pd.notna(movie_name) and movie_name != '':
                    total_movie_mentions_processed += 1
                    
                    movie_id = self.get_movie_id(movie_name)
                    
                    if movie_id is not None:
                        recommended_movies.append(movie_id)
                        movies_matched += 1
                    else:
                        movies_not_in_db += 1
            
            if not conversation:
                dialogs_skipped_no_conv += 1
                continue
                
            if not recommended_movies:
                dialogs_skipped_no_movies += 1
                continue
            
            dialogs.append({
                'dialog_id': dialog_id,
                'conversation': ' '.join(conversation),
                'recommended_movies': list(set(recommended_movies))
            })
            
            if max_dialogs and len(dialogs) >= max_dialogs:
                break
        
        
        print(f"Loading Summary")
        print(f"  Valid dialogs loaded: {len(dialogs)}")
        print(f"  Dialogs skipped (no conversation): {dialogs_skipped_no_conv}")
        print(f"  Dialogs skipped (no matching movies): {dialogs_skipped_no_movies}")
        print(f"  Total movie mentions processed: {total_movie_mentions_processed}")
        print(f"  Movies matched to database: {movies_matched}")
        print(f"  Movies NOT in database: {movies_not_in_db}")
        print(f"  Match rate: {movies_matched/total_movie_mentions_processed*100:.1f}%")
        
        return dialogs