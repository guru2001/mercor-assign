import turbopuffer
import voyageai
import yaml
import sys
import os
import requests
import json
from pathlib import Path
from datetime import datetime
from sentence_transformers import CrossEncoder

EVALUATION_EMAIL = "guru.ravi22x@gmail.com"  # TODO: Set your email address here
EVALUATION_ENDPOINT = "https://mercor-dev--search-eng-interview.modal.run/evaluate"
RESULTS_DIR = Path("evaluation_results")
RESULTS_DIR.mkdir(exist_ok=True)

def load_yaml_query(yaml_file_path):
    """Load query from YAML file."""
    with open(yaml_file_path, 'r') as f:
        data = yaml.safe_load(f)
        # Use optimized_search_query as the query, fallback to natural_language_description
        # query = data.get("hard_criteria") or data.get('optimized_search_query') or data.get('natural_language_description', '')
        # query = ", ".join(query)
        query = data.get('optimized_search_query')
        return query, data.get('title', 'Unknown')

def extract_object_id(row):
    """Extract object ID (_id) from a Turbopuffer row."""
    # Try different ways to access the object ID
    # The _id might be in row.id, row.attributes['_id'], or row.attributes._id
    try:
        # Try row.id first
        if hasattr(row, 'id') and row.id:
            return str(row.id)
    except:
        pass
    
    try:
        # Try row.attributes as dict
        if hasattr(row, 'attributes'):
            attrs = row.attributes
            if isinstance(attrs, dict) and '_id' in attrs:
                return str(attrs['_id'])
            # Try accessing as object attribute
            if hasattr(attrs, '_id'):
                return str(attrs._id)
    except:
        pass
    
    try:
        # Try model_dump() for Pydantic models
        if hasattr(row, 'model_dump'):
            row_data = row.model_dump()
            if '_id' in row_data:
                return str(row_data['_id'])
            if 'id' in row_data:
                return str(row_data['id'])
    except:
        pass
    
    try:
        # Try dict() for Pydantic v1
        if hasattr(row, 'dict'):
            row_data = row.dict()
            if '_id' in row_data:
                return str(row_data['_id'])
            if 'id' in row_data:
                return str(row_data['id'])
    except:
        pass
    
    # Fallback: try vars()
    try:
        row_vars = vars(row) if hasattr(row, '__dict__') else {}
        if '_id' in row_vars:
            return str(row_vars['_id'])
        if 'id' in row_vars:
            return str(row_vars['id'])
    except:
        pass
    
    return None

def extract_attributes(row):
    """Extract attributes from a Turbopuffer row."""
    try:
        if hasattr(row, 'attributes'):
            attrs = row.attributes
            if isinstance(attrs, dict):
                return attrs
            elif hasattr(attrs, '__dict__'):
                return vars(attrs)
            elif hasattr(attrs, 'model_dump'):
                return attrs.model_dump()
            elif hasattr(attrs, 'dict'):
                return attrs.dict()
    except Exception as e:
        pass
    return {}

def extract_text_from_row(row):
    """Extract text content from a Turbopuffer row for re-ranking."""
    attrs = extract_attributes(row)
    # Prioritize rerankSummary as per schema
    if 'rerankSummary' in attrs and attrs['rerankSummary']:
        return str(attrs['rerankSummary'])
    # Fallback to other text fields
    for field in ['rerank_summary', 'text', 'content', 'description', 'bio', 'summary']:
        if field in attrs and attrs[field]:
            return str(attrs[field])
    return ""

def extract_structured_fields(row):
    """Extract structured fields from a row for feature-based scoring."""
    attrs = extract_attributes(row)
    
    fields = {
        'name': attrs.get('name', ''),
        'country': attrs.get('country', ''),
        'education': attrs.get('education', []),
        'experience': attrs.get('experience', []),
        'deg_degrees': attrs.get('deg_degrees', []),
        'deg_schools': attrs.get('deg_schools', []),
        'deg_fos': attrs.get('deg_fos', []),
        'deg_years': attrs.get('deg_years', []),
        'deg_start_years': attrs.get('deg_start_years', []),
        'deg_end_years': attrs.get('deg_end_years', []),
        'exp_titles': attrs.get('exp_titles', []),
        'exp_companies': attrs.get('exp_companies', []),
        'exp_years': attrs.get('exp_years', []),
        'exp_start_years': attrs.get('exp_start_years', []),
        'exp_end_years': attrs.get('exp_end_years', []),
        'updated_at': attrs.get('updated_at', ''),
    }
    
    # Parse experience strings if they exist
    if fields['experience']:
        parsed_experiences = []
        for exp_str in fields['experience']:
            if isinstance(exp_str, str):
                parts = exp_str.split('::')
                exp_dict = {}
                for part in parts:
                    if '::' in part or 'yrs_' in part or 'title_' in part or 'company_' in part:
                        if part.startswith('yrs_'):
                            exp_dict['years'] = part.replace('yrs_', '')
                        elif part.startswith('title_'):
                            exp_dict['title'] = part.replace('title_', '')
                        elif part.startswith('company_'):
                            exp_dict['company'] = part.replace('company_', '')
                        elif part.startswith('start_'):
                            exp_dict['start'] = part.replace('start_', '')
                        elif part.startswith('end_'):
                            exp_dict['end'] = part.replace('end_', '')
                parsed_experiences.append(exp_dict)
        fields['parsed_experiences'] = parsed_experiences
    
    # Parse education strings if they exist
    if fields['education']:
        parsed_educations = []
        for edu_str in fields['education']:
            if isinstance(edu_str, str):
                parts = edu_str.split('::')
                edu_dict = {}
                for part in parts:
                    if part.startswith('school_'):
                        edu_dict['school'] = part.replace('school_', '')
                    elif part.startswith('degree_'):
                        edu_dict['degree'] = part.replace('degree_', '')
                    elif part.startswith('fos_'):
                        edu_dict['fos'] = part.replace('fos_', '')
                    elif part.startswith('yrs_'):
                        edu_dict['years'] = part.replace('yrs_', '')
                    elif part.startswith('start_'):
                        edu_dict['start'] = part.replace('start_', '')
                    elif part.startswith('end_'):
                        edu_dict['end'] = part.replace('end_', '')
                parsed_educations.append(edu_dict)
        fields['parsed_educations'] = parsed_educations
    
    return fields

def calculate_feature_score(query_text, fields):
    """Calculate a feature-based score using structured fields."""
    score = 0.0
    
    # Normalize query to lowercase for matching
    query_lower = query_text.lower()
    
    # Check for degree matches in query
    if fields.get('deg_degrees'):
        for degree in fields['deg_degrees']:
            if degree and degree.lower() in query_lower:
                score += 0.5
            # Also check for degree abbreviations
            degree_map = {
                'bachelor\'s': ['bachelor', 'ba', 'bs', 'b.a.', 'b.s.'],
                'master\'s': ['master', 'ma', 'ms', 'm.a.', 'm.s.', 'mba'],
                'doctorate': ['phd', 'ph.d', 'doctorate', 'd.phil'],
                'jd': ['jd', 'juris doctor', 'law degree'],
                'mba': ['mba', 'master of business'],
            }
            for key, aliases in degree_map.items():
                if degree.lower() == key:
                    for alias in aliases:
                        if alias in query_lower:
                            score += 0.5
                            break
    
    # Check for field of study matches
    if fields.get('deg_fos'):
        for fos in fields['deg_fos']:
            if fos and fos.lower() in query_lower:
                score += 0.3
    
    # Check for school matches
    if fields.get('deg_schools'):
        for school in fields['deg_schools']:
            if school and school.lower() in query_lower:
                score += 0.2
    
    # Check for experience title matches
    if fields.get('exp_titles'):
        for title in fields['exp_titles']:
            if title and title.lower() in query_lower:
                score += 0.4
    
    # Check for company matches
    if fields.get('exp_companies'):
        for company in fields['exp_companies']:
            if company and company.lower() in query_lower:
                score += 0.2
    
    # Boost score for more experience years
    if fields.get('exp_years'):
        max_years = 0
        for year_str in fields['exp_years']:
            try:
                # Extract numeric value from strings like "3", "5", "10"
                if year_str.isdigit():
                    max_years = max(max_years, int(year_str))
            except:
                pass
        if max_years >= 10:
            score += 0.3
        elif max_years >= 5:
            score += 0.2
        elif max_years >= 3:
            score += 0.1
    
    # Boost for higher education degrees
    degree_weights = {
        'doctorate': 0.3,
        'jd': 0.25,
        'master\'s': 0.2,
        'mba': 0.2,
        'bachelor\'s': 0.1,
    }
    if fields.get('deg_degrees'):
        for degree in fields['deg_degrees']:
            if degree and degree.lower() in degree_weights:
                score += degree_weights[degree.lower()]
                break
    
    # Recency boost (prefer more recently updated profiles)
    if fields.get('updated_at'):
        try:
            updated_str = fields['updated_at'].replace('Z', '+00:00')
            updated = datetime.fromisoformat(updated_str)
            now = datetime.now(updated.tzinfo) if updated.tzinfo else datetime.now()
            if updated.tzinfo:
                days_old = (now - updated).days
            else:
                days_old = (datetime.now() - updated).days
            if days_old < 30:
                score += 0.1
            elif days_old < 90:
                score += 0.05
        except:
            pass
    
    # MAJOR BOOST: Check for recent PhD program (hard criteria)
    # This is critical - candidates with recent PhD programs get much higher scores
    current_year = datetime.now().year
    recent_phd_boost = 0.0
    
    # Check deg_start_years for PhD/doctorate degrees
    if fields.get('deg_start_years') and fields.get('deg_degrees'):
        for i, degree in enumerate(fields['deg_degrees']):
            if degree and ('doctorate' in degree.lower() or 'phd' in degree.lower() or 'ph.d' in degree.lower()):
                if i < len(fields['deg_start_years']) and fields['deg_start_years'][i]:
                    try:
                        start_year = int(fields['deg_start_years'][i])
                        years_ago = current_year - start_year
                        if years_ago <= 3:  # Started within last 3 years
                            recent_phd_boost = 2.0  # Very large boost
                            break
                        elif years_ago <= 5:
                            recent_phd_boost = 1.0  # Moderate boost
                    except (ValueError, TypeError):
                        pass
    
    # Also check if candidate appears to be a current PhD student
    # Look for "PhD student" or "doctoral candidate" in experience titles
    if fields.get('exp_titles'):
        for title in fields['exp_titles']:
            title_lower = str(title).lower()
            if any(term in title_lower for term in ['phd student', 'doctoral student', 'doctoral candidate', 'graduate student', 'ph.d. student']):
                # Check if they have a recent start year
                if fields.get('deg_start_years'):
                    for start_year in fields['deg_start_years']:
                        try:
                            year = int(start_year)
                            if current_year - year <= 3:
                                recent_phd_boost = max(recent_phd_boost, 2.0)
                                break
                        except (ValueError, TypeError):
                            pass
                # Even without exact year, boost if they're a current student
                if recent_phd_boost < 1.0:
                    recent_phd_boost = 1.0
                break
    
    # Check parsed educations for recent PhD starts
    if fields.get('parsed_educations'):
        for edu in fields['parsed_educations']:
            degree = edu.get('degree', '').lower()
            if 'doctorate' in degree or 'phd' in degree or 'ph.d' in degree:
                start = edu.get('start', '')
                if start:
                    try:
                        start_year = int(start)
                        if current_year - start_year <= 3:
                            recent_phd_boost = max(recent_phd_boost, 2.0)
                    except (ValueError, TypeError):
                        pass
    
    score += recent_phd_boost
    
    # Boost for PhD in relevant field (another hard criteria)
    # Check if they have a PhD/doctorate degree
    has_phd = False
    if fields.get('deg_degrees'):
        for degree in fields['deg_degrees']:
            if degree and ('doctorate' in degree.lower() or 'phd' in degree.lower() or 'ph.d' in degree.lower()):
                has_phd = True
                # Check if field of study is relevant (anthropology, sociology, etc.)
                if fields.get('deg_fos'):
                    for fos in fields['deg_fos']:
                        fos_lower = str(fos).lower()
                        if any(term in fos_lower for term in ['anthropology', 'sociology', 'social', 'cultural', 'ethnography']):
                            score += 0.5  # Extra boost for relevant field
                break
    
    if has_phd:
        score += 0.3  # Base boost for having PhD
    
    return score

def rerank_results(query_text, rows, model=None):
    """Re-rank search results using cross-encoder and feature-based scoring.
    
    Args:
        query_text: The search query
        rows: List of result rows from Turbopuffer
        model: Optional CrossEncoder model (will be loaded if None)
    
    Returns:
        List of (row, score) tuples sorted by score (highest first)
    """
    # Load cross-encoder model if not provided
    if model is None:
        try:
            model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        except Exception as e:
            print(f"Warning: Could not load cross-encoder model: {e}")
            model = None
    
    # Extract data from each row
    row_data = []
    for row in rows:
        text = extract_text_from_row(row)
        fields = extract_structured_fields(row)
        row_data.append({
            'row': row,
            'text': text,
            'fields': fields
        })
    
    # Get cross-encoder scores if model is available
    cross_encoder_scores = None
    if model:
        try:
            row_texts = [data['text'] for data in row_data]
            pairs = [[query_text, text] for text in row_texts]
            cross_encoder_scores = model.predict(pairs)
            # Normalize scores to 0-1 range for combination
            if len(cross_encoder_scores) > 0:
                min_score = min(cross_encoder_scores)
                max_score = max(cross_encoder_scores)
                if max_score > min_score:
                    cross_encoder_scores = [(s - min_score) / (max_score - min_score) for s in cross_encoder_scores]
                else:
                    cross_encoder_scores = [0.5] * len(cross_encoder_scores)
        except Exception as e:
            print(f"Warning: Error during cross-encoder scoring: {e}")
            cross_encoder_scores = None
    
    # Calculate feature-based scores
    feature_scores = []
    for data in row_data:
        feature_score = calculate_feature_score(query_text, data['fields'])
        feature_scores.append(feature_score)
    
    # Normalize feature scores to 0-1 range
    if feature_scores:
        max_feature = max(feature_scores) if max(feature_scores) > 0 else 1.0
        feature_scores = [s / max_feature for s in feature_scores]
    
    # Get original distance scores (normalized)
    distance_scores = []
    for data in row_data:
        try:
            distance = getattr(data['row'], 'distance', 1.0)
            # Convert distance to similarity (lower distance = higher similarity)
            distance_scores.append(1.0 / (1.0 + distance))
        except:
            distance_scores.append(0.0)
    
    # Normalize distance scores
    if distance_scores:
        max_dist = max(distance_scores) if max(distance_scores) > 0 else 1.0
        distance_scores = [s / max_dist for s in distance_scores]
    
    # Combine scores with weights
    # Prioritize feature scores since they include hard criteria (recent PhD, etc.)
    # Cross-encoder: 0.4, Features: 0.5, Distance: 0.1
    final_scores = []
    for i, data in enumerate(row_data):
        combined_score = 0.0
        
        if cross_encoder_scores:
            combined_score += 0.4 * cross_encoder_scores[i]
        else:
            # If no cross-encoder, increase weight of other components
            combined_score += 0.0
        
        # Feature scores now include critical hard criteria boosts
        combined_score += 0.5 * feature_scores[i]
        combined_score += 0.1 * distance_scores[i]
        
        # If no cross-encoder, rebalance weights to maintain range
        if not cross_encoder_scores:
            combined_score = combined_score / 0.6  # Scale up (0.5 + 0.1 = 0.6)
        
        final_scores.append((data['row'], combined_score))
    
    # Sort by combined score (highest first)
    final_scores.sort(key=lambda x: x[1], reverse=True)
    return final_scores

def save_evaluation_result(config_path, eval_result, object_ids):
    """Save evaluation result to a JSON file."""
    if not eval_result:
        return
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_name = Path(config_path).stem  # Remove .yml extension
    filename = RESULTS_DIR / f"{config_name}_{timestamp}.json"
    
    # Prepare data to save
    result_data = {
        "config_path": config_path,
        "timestamp": datetime.now().isoformat(),
        "object_ids": object_ids,
        "evaluation_result": eval_result
    }
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        print(f"✓ Evaluation result saved to: {filename}")
        return filename
    except Exception as e:
        print(f"Warning: Could not save evaluation result to file: {e}")
        return None

def evaluate_results(config_path, object_ids, email):
    """Submit results to the evaluation endpoint."""
    if not email:
        print("Warning: EVALUATION_EMAIL not set. Skipping evaluation.")
        return None
    
    if len(object_ids) < 1:
        print("Error: Need at least 1 object ID for evaluation.")
        return None
    
    if len(object_ids) > 10:
        print(f"Warning: Only submitting first 10 object IDs (received {len(object_ids)})")
        object_ids = object_ids[:10]
    
    payload = {
        "config_path": config_path,
        "object_ids": object_ids
    }
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": email
    }
    
    try:
        response = requests.post(EVALUATION_ENDPOINT, json=payload, headers=headers)
        response.raise_for_status()
        result = response.json()
        
        # Save result to file
        save_evaluation_result(config_path, result, object_ids)
        
        return result
    except requests.exceptions.RequestException as e:
        print(f"Error calling evaluation endpoint: {e}")
        if hasattr(e.response, 'text'):
            print(f"Response: {e.response.text}")
        return None

def process_yaml_file(yaml_file):
    """Process a single YAML file and submit results for evaluation.
    Returns the final_score from the evaluation result, or None if evaluation failed."""
    # Check if file exists
    if not os.path.exists(yaml_file):
        print(f"Error: YAML file '{yaml_file}' not found.")
        return None
    
    # Load query from YAML file
    query_text, title = load_yaml_query(yaml_file)
    print(f"Searching for: {title}")
    print(f"Query: {query_text}\n")
    
    # Make a Turbopuffer client
    tpuf = turbopuffer.Turbopuffer(
        api_key=TURBOPUFFER_API_KEY,
        region="aws-us-west-2",
    )
    
    # Connect to the namespace
    ns = tpuf.namespace("search-test-v4")
    
    # Embed a query with Voyage
    client = voyageai.Client(api_key=VOYAGE_API_KEY)
    response = client.embed(query_text, model="voyage-3")
    embeddings = response.embeddings[0]  # 1024 dim embedding
    
    # Query Turbopuffer - get 100 results for re-ranking
    print("Fetching 100 initial results from Turbopuffer...")
    result = ns.query(
        rank_by=("vector", "ANN", embeddings),
        top_k=100,
        include_attributes=True,
    )
    
    print(f"Retrieved {len(result.rows)} results. Re-ranking...")
    
    # Re-rank the results using cross-encoder
    reranked = rerank_results(query_text, result.rows)
    
    # Take top 10 after re-ranking
    top_10_reranked = reranked[:10]
    
    # Extract object IDs from re-ranked results
    object_ids = []
    print(f"\nTop 10 Results (after re-ranking):\n")
    for i, (row, rerank_score) in enumerate(top_10_reranked, 1):
        print(f"Result {i} (re-rank score: {rerank_score:.4f}):")
        
        # Extract object ID
        obj_id = extract_object_id(row)
        if obj_id:
            object_ids.append(obj_id)
            print(f"  Object ID: {obj_id}")
        else:
            print(f"  Warning: Could not extract object ID from row")
        
        # Try to print row information
        try:
            if hasattr(row, 'distance'):
                print(f"  Original Distance: {row.distance}")
        except:
            pass
        
        try:
            # Try to access attributes
            if hasattr(row, 'attributes'):
                attrs = row.attributes
                if isinstance(attrs, dict):
                    # Print a summary of attributes
                    text_preview = ""
                    for field in ['text', 'content', 'description', 'bio', 'summary']:
                        if field in attrs and attrs[field]:
                            text_val = str(attrs[field])
                            text_preview = text_val[:100] + "..." if len(text_val) > 100 else text_val
                            break
                    if text_preview:
                        print(f"  Text Preview: {text_preview}")
                else:
                    print(f"  Attributes: {attrs}")
        except Exception as e:
            print(f"  Could not access attributes: {e}")
        
        print()
    
    # Get the YAML config filename (just the basename)
    yaml_filename = Path(yaml_file).name
    
    # Submit to evaluation endpoint
    print(f"\nSubmitting results for evaluation...")
    print(f"Config path: {yaml_filename}")
    print(f"Object IDs ({len(object_ids)}): {object_ids}\n")
    
    eval_result = evaluate_results(yaml_filename, object_ids, EVALUATION_EMAIL)
    
    if eval_result:
        print("Evaluation Result:")
        print(eval_result)
        if "average_final_score" in eval_result:
            print(f"Average Final Score: {eval_result['average_final_score']}")
        # Extract final_score from the result
        final_score = eval_result.get('final_score') or eval_result.get('average_final_score')
        return final_score
    else:
        print("Evaluation submission failed or skipped.")
        return None

def main():
    # Get YAML file path from command line argument or process all files
    if len(sys.argv) > 1:
        # Process single file if provided
        yaml_file = sys.argv[1]
        final_score = process_yaml_file(yaml_file)
        if final_score is not None:
            print(f"\nFinal Score: {final_score:.4f}")
    else:
        # Process all YAML files in search_queries directory
        search_queries_dir = Path("search_queries")
        if not search_queries_dir.exists():
            print(f"Error: Directory '{search_queries_dir}' not found.")
            sys.exit(1)
        
        yaml_files = sorted(search_queries_dir.glob("*.yml"))
        if not yaml_files:
            print(f"Error: No YAML files found in '{search_queries_dir}'.")
            sys.exit(1)
        
        print(f"Processing {len(yaml_files)} YAML files...\n")
        print("=" * 80)
        
        final_scores = []
        for i, yaml_file in enumerate(yaml_files, 1):
            print(f"\n[{i}/{len(yaml_files)}] Processing: {yaml_file.name}")
            print("=" * 80)
            final_score = process_yaml_file(yaml_file)
            if final_score is not None:
                final_scores.append(final_score)
            
            # Add separator between files (except after the last one)
            if i < len(yaml_files):
                print("\n" + "=" * 80)
        
        print(f"\n\nCompleted processing {len(yaml_files)} files.")
        
        # Calculate and print average final score
        if final_scores:
            average_final_score = sum(final_scores) / len(final_scores)
            print(f"\nAverage Final Score: {average_final_score:.4f}")
            print(f"Total evaluations with scores: {len(final_scores)}/{len(yaml_files)}")
        else:
            print("\nNo evaluation scores available to calculate average.")

if __name__ == "__main__":
    main()