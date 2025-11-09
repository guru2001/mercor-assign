import csv
import yaml
import re
from pathlib import Path
from openai import OpenAI
import os


def parse_csv_row(row):
    """Parse a CSV row, handling multi-line fields."""
    title = row[0].strip()
    description = row[1].strip()
    hard_criteria = row[2].strip()
    soft_criteria = row[3].strip()
    yaml_file = row[4].strip()
    
    return {
        'title': title,
        'description': description,
        'hard_criteria': hard_criteria,
        'soft_criteria': soft_criteria,
        'yaml_file': yaml_file
    }


def parse_criteria(criteria_text):
    """Parse criteria text into a list of individual criteria."""
    # Split by numbered list pattern (1., 2., etc.)
    criteria_list = re.split(r'\n?\d+\.\s*', criteria_text)
    # Filter out empty strings and clean up
    criteria_list = [c.strip() for c in criteria_list if c.strip()]
    return criteria_list


def generate_search_query_with_llm(role_data, client):
    """Generate an optimized search query using LLM that focuses only on hard criteria."""
    title = role_data['title']
    description = role_data['description']
    hard_criteria_list = parse_criteria(role_data['hard_criteria'])
    soft_criteria_list = parse_criteria(role_data['soft_criteria'])
    
    # Build prompt for LLM
    hard_criteria_text = "\n".join([f"- {crit}" for crit in hard_criteria_list])
    
    prompt = f"""
    You are a search query optimization expert helping a recruiter find ideal candidates
    through a semantic vector search engine that retrieves profiles based on text embeddings.

    Role Title: {title}

    Hard Criteria (MUST-HAVE):
    {hard_criteria_text}

    Instructions:
    1. Write ONE concise, natural-language search query (max ~40 words).
    2. The query should clearly express ALL the hard criteria — these must appear in candidate profiles.
    3. Focus ONLY on the hard criteria provided above.
    4. Focus on phrasing typical of LinkedIn bios or resume summaries.
    5. Make it semantically rich and suitable for vector embedding retrieval.
    6. Return ONLY the final search query text, nothing else.

    Example format:
    "Senior corporate tax attorney (JD, 3+ years) with expertise in IRS audits, tax compliance, and corporate transaction structuring."
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert at creating optimized search queries for candidate matching systems."},
                {"role": "user", "content": prompt}
            ]
            # Omitting temperature argument to use the model default,
            # because this model only supports the default temperature.
        )
        
        optimized_query = response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Error generating query for {title}: {e}")
        # Fallback to a simple combination using only hard criteria
        if hard_criteria_list:
            optimized_query = ", ".join(hard_criteria_list)
        else:
            optimized_query = ""
    
    return {
        'title': title,
        'description': description,
        'hard_criteria': hard_criteria_list,
        'soft_criteria': soft_criteria_list,
        'optimized_search_query': optimized_query
    }


def main():
    # Get OpenAI API key
    oai_key = os.getenv("OPENAI_API_KEY")
    if not oai_key:
        # Try to read from main.py as fallback
        try:
            with open("main.py", "r") as f:
                content = f.read()
                match = re.search(r'OAI_KEY="([^"]+)"', content)
                if match:
                    oai_key = match.group(1)
        except:
            pass
    
    if not oai_key:
        raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable or ensure OAI_KEY is in main.py")
    
    client = OpenAI(api_key=oai_key)
    
    csv_file = Path("Copy of Off Platform Search Evaluation Criteria - Sheet1.csv")
    output_dir = Path("search_queries")
    output_dir.mkdir(exist_ok=True)
    
    roles = []
    role_files = []
    
    # Read CSV file
    with open(csv_file, 'r', encoding='utf-8') as f:
        # Use csv.reader to handle quoted fields with newlines
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        
        for row in reader:
            if len(row) >= 5 and row[0].strip():  # Ensure row has all required fields
                role_data = parse_csv_row(row)
                print(f"\nGenerating search query for: {role_data['title']}...")
                query_data = generate_search_query_with_llm(role_data, client)
                roles.append(query_data)
                role_files.append(role_data['yaml_file'])
                
                # Write YAML file
                yaml_file_path = output_dir / role_data['yaml_file']
                yaml_output = {
                    'title': query_data['title'],
                    'natural_language_description': query_data['description'],
                    'hard_criteria': query_data['hard_criteria'],
                    'soft_criteria': query_data['soft_criteria'],
                    'optimized_search_query': query_data['optimized_search_query']
                }
                
                with open(yaml_file_path, 'w', encoding='utf-8') as yf:
                    yaml.dump(yaml_output, yf, default_flow_style=False, sort_keys=False, allow_unicode=True)
                
                print(f"✓ Generated: {yaml_file_path}")
    
    # Create summary file
    summary = {
        'total_roles': len(roles),
        'roles': [{'title': r['title'], 'yaml_file': role_files[i]} for i, r in enumerate(roles)]
    }
    
    with open(output_dir / "summary.yml", 'w', encoding='utf-8') as f:
        yaml.dump(summary, f, default_flow_style=False, sort_keys=False)
    
    print(f"\n{'='*60}")
    print(f"✓ Generated {len(roles)} search query files in {output_dir}/")
    print(f"✓ Summary saved to search_queries/summary.yml")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

