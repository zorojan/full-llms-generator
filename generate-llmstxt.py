#!/usr/bin/env python3
"""
Generate llms.txt and llms-full.txt files for a website using Firecrawl and OpenAI.

This script:
1. Maps all URLs from a website using Firecrawl's /map endpoint
2. Scrapes each URL to get the content
3. Uses OpenAI to generate titles and descriptions
4. Creates llms.txt (list of pages with descriptions) and llms-full.txt (full content)
"""

import os
import sys
import json
import time
import argparse
import logging
import re
import hashlib
from typing import Dict, List, Optional, Tuple
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from openai import OpenAI
from dotenv import load_dotenv
import trafilatura
from readability import Document as ReadabilityDocument
import markdownify

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Regex patterns for UI/noise lines that should be removed
NOISE_PATTERNS = [
    re.compile(r'^!\[.*?\]\(.*?\)$'),                          # image-only lines
    re.compile(r'^\[View\s.*?\]\(.*?\)$'),                     # "View case/all" nav links
    re.compile(r'^\[(?:Get in touch|Learn More|Check out|Choose model|More|Apply now|View details).*?\]\(.*?\)$', re.IGNORECASE),
    re.compile(r'^(?:Full Name|Email|Message|Attach file|Send)$', re.IGNORECASE),  # form fields
    re.compile(r'^#{1,6}\s*CONTACT\s*US', re.IGNORECASE),       # contact headers
    re.compile(r'^(?:Previous|Next|PreviousNext|Vorherige.*|Nächste.*)$', re.IGNORECASE),  # pagination
    re.compile(r'^Show\s*more\s*less$', re.IGNORECASE),          # toggle buttons
    re.compile(r'^Showmoreless$', re.IGNORECASE),
    re.compile(r'^\*\s*\d+$'),                                  # pagination bullets
    re.compile(r'^-\s*\d+$'),                                   # pagination list items
    re.compile(r'^\d+\.?\d*$'),                                 # standalone numbers (100+, 19+, 50%, 90%)
    re.compile(r'^\d+[%+]?$'),
    re.compile(r'^By submitting the form.*$', re.IGNORECASE),   # form disclaimers
    re.compile(r'^\[View case\]\(.*?\)$', re.IGNORECASE),
    re.compile(r'^\[View all\]\(.*?\)$', re.IGNORECASE),
    re.compile(r'^\[Check the original\]\(.*?\)$', re.IGNORECASE),
    re.compile(r'^\[Check out all.*?\]\(.*?\)$', re.IGNORECASE),
]


class FirecrawlLLMsTextGenerator:
    """Generate llms.txt files using Firecrawl and OpenAI."""
    
    def __init__(self, firecrawl_api_key: str, openai_api_key: str, exclude_patterns: Optional[List[str]] = None, boilerplate_threshold: float = 0.3):
        """Initialize the generator with API keys."""
        self.firecrawl_api_key = firecrawl_api_key
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.exclude_patterns = exclude_patterns or []
        self.boilerplate_threshold = boilerplate_threshold
        self.firecrawl_base_url = "https://api.firecrawl.dev/v1"
        self.headers = {
            "Authorization": f"Bearer {self.firecrawl_api_key}",
            "Content-Type": "application/json"
        }
    
    def should_exclude(self, url: str) -> bool:
        """Check if a URL should be excluded based on patterns."""
        for pattern in self.exclude_patterns:
            if pattern in url:
                return True
        return False
    
    def split_into_blocks(self, markdown: str) -> List[str]:
        """Split markdown into logical blocks by paragraph boundaries."""
        blocks = re.split(r'\n{2,}', markdown.strip())
        return [b.strip() for b in blocks if b.strip()]

    def normalize_block(self, block: str) -> str:
        """Normalize a block for hashing/comparison."""
        text = re.sub(r'\s+', ' ', block.strip().lower())
        # Remove markdown link URLs to compare text content only
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        return text

    def detect_boilerplate(self, pages: List[Dict], threshold: float = 0.3) -> set:
        """Detect boilerplate blocks appearing on many pages."""
        block_page_count = Counter()
        total_pages = len(pages)

        if total_pages < 3:
            return set()

        for page in pages:
            blocks = self.split_into_blocks(page["markdown"])
            seen_in_page = set()
            for block in blocks:
                normalized = self.normalize_block(block)
                if len(normalized) < 20:
                    continue
                h = hashlib.md5(normalized.encode()).hexdigest()
                if h not in seen_in_page:
                    block_page_count[h] += 1
                    seen_in_page.add(h)

        min_pages = max(3, int(total_pages * threshold))
        boilerplate = {h for h, count in block_page_count.items() if count >= min_pages}

        logger.info(f"Boilerplate detection: {len(boilerplate)} patterns found (threshold: {min_pages}/{total_pages} pages)")
        return boilerplate

    def clean_page_content(self, markdown: str, boilerplate_hashes: set) -> str:
        """Remove boilerplate blocks and noise lines from page content."""
        # Step 1: Remove noise lines via regex
        markdown = self.remove_noise_lines(markdown)

        # Step 2: Block-level boilerplate removal
        blocks = self.split_into_blocks(markdown)
        clean_blocks = []

        for block in blocks:
            normalized = self.normalize_block(block)
            if len(normalized) < 5:
                continue
            if len(normalized) < 20:
                # Keep short blocks only if they look like headings
                if block.strip().startswith('#'):
                    clean_blocks.append(block)
                continue
            h = hashlib.md5(normalized.encode()).hexdigest()
            if h not in boilerplate_hashes:
                clean_blocks.append(block)

        result = '\n\n'.join(clean_blocks)
        result = re.sub(r'\n{3,}', '\n\n', result)
        return result.strip()

    def remove_noise_lines(self, text: str) -> str:
        """Remove UI artifacts, form fields, image-only lines, and navigation via regex."""
        lines = text.split('\n')
        clean_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                clean_lines.append(line)
                continue
            if any(p.match(stripped) for p in NOISE_PATTERNS):
                continue
            clean_lines.append(line)
        return '\n'.join(clean_lines)

    def extract_clean_content(self, html: str, fallback_markdown: str) -> str:
        """Extract clean content using trafilatura, with readability+markdownify fallback."""
        # Primary: trafilatura
        if html:
            extracted = trafilatura.extract(
                html,
                include_tables=True,
                include_links=True,
                include_formatting=True,
                output_format='txt',
                favor_precision=True,
            )
            if extracted and len(extracted.strip()) > 100:
                logger.debug("Content extracted via trafilatura")
                return extracted.strip()

            # Fallback: readability-lxml + markdownify
            try:
                doc = ReadabilityDocument(html)
                clean_html = doc.summary()
                if clean_html and len(clean_html.strip()) > 100:
                    md = markdownify.markdownify(
                        clean_html,
                        heading_style="ATX",
                        strip=['img', 'script', 'style', 'form', 'input', 'button', 'nav', 'footer'],
                    )
                    if md and len(md.strip()) > 100:
                        logger.debug("Content extracted via readability+markdownify")
                        return md.strip()
            except Exception as e:
                logger.debug(f"Readability fallback failed: {e}")

        # Last resort: Firecrawl markdown as-is
        logger.debug("Using Firecrawl markdown fallback")
        return fallback_markdown.strip() if fallback_markdown else ""

    def map_website(self, url: str, limit: int = 100) -> List[str]:
        """Map a website to get all URLs."""
        logger.info(f"Mapping website: {url} (limit: {limit})")
        
        try:
            response = requests.post(
                f"{self.firecrawl_base_url}/map",
                headers=self.headers,
                json={
                    "url": url,
                    "limit": limit,
                    "includeSubdomains": False,
                    "ignoreSitemap": False
                }
            )
            response.raise_for_status()
            
            data = response.json()
            if data.get("success") and data.get("links"):
                urls = data["links"]
                logger.info(f"Found {len(urls)} URLs")
                return urls
            else:
                logger.error(f"Failed to map website: {data}")
                return []
                
        except Exception as e:
            logger.error(f"Error mapping website: {e}")
            return []
    
    def scrape_url(self, url: str) -> Optional[Dict]:
        """Scrape a single URL, returning both HTML and markdown."""
        logger.debug(f"Scraping URL: {url}")
        
        try:
            response = requests.post(
                f"{self.firecrawl_base_url}/scrape",
                headers=self.headers,
                json={
                    "url": url,
                    "formats": ["html", "markdown"],
                    "onlyMainContent": True,
                    "timeout": 30000
                }
            )
            response.raise_for_status()
            
            data = response.json()
            if data.get("success") and data.get("data"):
                return {
                    "url": url,
                    "html": data["data"].get("html", ""),
                    "markdown": data["data"].get("markdown", ""),
                    "metadata": data["data"].get("metadata", {})
                }
            else:
                logger.error(f"Failed to scrape {url}: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def generate_description(self, url: str, markdown: str) -> Tuple[str, str]:
        """Generate title and description using OpenAI."""
        logger.debug(f"Generating description for: {url}")
        
        prompt = f"""Analyze this page and extract its factual essence.

URL: {url}

Rules:
- IGNORE marketing language, promotional claims, CTAs, and generic filler.
- IGNORE phrases like "industry-leading", "best-in-class", "trusted by thousands", "transform your business".
- FOCUS only on what the page actually documents, explains, or provides.
- Prefer technical, factual, and specific information over generic statements.
- If the page is purely promotional with no substance, set description to "Promotional page with no substantive content".

Return JSON:
{{
    "title": "3-5 word factual topic title",
    "description": "10-15 word summary of the actual informational content, not the marketing pitch"
}}"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a technical content analyst. You extract factual substance from web pages, ignoring marketing fluff. Your summaries help LLMs understand what information a page actually contains."
                    },
                    {
                        "role": "user",
                        "content": f"{prompt}\n\nPage content:\n{markdown[:4000]}"
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
                max_tokens=100
            )
            
            result = json.loads(response.choices[0].message.content)
            return result.get("title", "Page"), result.get("description", "No description available")
            
        except Exception as e:
            logger.error(f"Error generating description: {e}")
            return "Page", "No description available"
    
    def process_url(self, url: str, index: int) -> Optional[Dict]:
        """Process a single URL: scrape, extract clean content, generate description."""
        scraped_data = self.scrape_url(url)
        if not scraped_data:
            return None

        html = scraped_data.get("html", "")
        fallback_md = scraped_data.get("markdown", "")

        if not html and not fallback_md:
            return None

        # Extract clean content via trafilatura/readability pipeline
        clean_content = self.extract_clean_content(html, fallback_md)
        if not clean_content:
            return None

        title, description = self.generate_description(url, clean_content)
        
        # Prefer metadata title for page headers, fall back to AI-generated
        metadata_title = scraped_data.get("metadata", {}).get("title", "")
        page_title = metadata_title.strip() if metadata_title else title
        
        return {
            "url": url,
            "title": title,
            "page_title": page_title,
            "description": description,
            "markdown": clean_content,
            "index": index
        }
    
    def generate_llmstxt(self, url: str, max_urls: int = 100) -> Dict[str, str]:
        """Generate llms.txt and llms-full.txt for a website."""
        logger.info(f"Generating llms.txt for {url}")
        
        # Step 1: Map the website
        urls = self.map_website(url, max_urls)
        if not urls:
            raise ValueError("No URLs found for the website")
        
        # Filter URLs based on exclusion patterns
        filtered_urls = []
        for u in urls:
            if not self.should_exclude(u):
                filtered_urls.append(u)
            else:
                logger.info(f"Excluding URL: {u}")
        
        urls = filtered_urls
        
        # Limit URLs to max_urls
        urls = urls[:max_urls]
        
        # Initialize output strings
        llmstxt = f"# {url} llms.txt\n\n"
        llms_fulltxt = ""
        
        # Process URLs in batches of 10
        batch_size = 10
        all_results = []
        
        for i in range(0, len(urls), batch_size):
            batch = urls[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(urls) + batch_size - 1)//batch_size}")
            
            # Process batch concurrently
            with ThreadPoolExecutor(max_workers=5) as executor:
                futures = {
                    executor.submit(self.process_url, url, i + j): (url, i + j)
                    for j, url in enumerate(batch)
                }
                
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        if result:
                            all_results.append(result)
                    except Exception as e:
                        url, idx = futures[future]
                        logger.error(f"Failed to process {url}: {e}")
            
            # Add a small delay between batches to avoid rate limiting
            if i + batch_size < len(urls):
                time.sleep(1)
        
        # Sort results by index to maintain order
        all_results.sort(key=lambda x: x["index"])
        
        # Detect and remove boilerplate
        logger.info("Detecting boilerplate content...")
        boilerplate_hashes = self.detect_boilerplate(all_results, self.boilerplate_threshold)
        
        # Build output strings
        for result in all_results:
            llmstxt += f"- [{result['title']}]({result['url']}): {result['description']}\n"
            
            clean_markdown = self.clean_page_content(result["markdown"], boilerplate_hashes)
            if clean_markdown:
                llms_fulltxt += f"# {result['page_title']}\nSource: {result['url']}\n\n{clean_markdown}\n\n\n"
        
        return {
            "llmstxt": llmstxt,
            "llms_fulltxt": llms_fulltxt.rstrip() + "\n",
            "num_urls_processed": len(all_results),
            "num_urls_total": len(urls)
        }


def main():
    """Main function to run the script."""
    parser = argparse.ArgumentParser(
        description="Generate llms.txt and llms-full.txt files for a website using Firecrawl and OpenAI"
    )
    parser.add_argument("url", help="The website URL to process")
    parser.add_argument(
        "--max-urls", 
        type=int, 
        default=20, 
        help="Maximum number of URLs to process (default: 20)"
    )
    parser.add_argument(
        "--output-dir", 
        default=".", 
        help="Directory to save output files (default: current directory)"
    )
    parser.add_argument(
        "--firecrawl-api-key",
        default=os.getenv("FIRECRAWL_API_KEY"),
        help="Firecrawl API key (default: from FIRECRAWL_API_KEY env var)"
    )
    parser.add_argument(
        "--openai-api-key",
        default=os.getenv("OPENAI_API_KEY"),
        help="OpenAI API key (default: from OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--no-full-text",
        action="store_true",
        help="Don't generate llms-full.txt file"
    )
    parser.add_argument(
        "--exclude",
        help="Comma-separated patterns to exclude (e.g., '/blog/,/admin/')"
    )
    parser.add_argument(
        "--boilerplate-threshold",
        type=float,
        default=0.3,
        help="Fraction of pages a block must appear on to be considered boilerplate (default: 0.3)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Validate API keys
    if not args.firecrawl_api_key:
        logger.error("Firecrawl API key not provided. Set FIRECRAWL_API_KEY environment variable or use --firecrawl-api-key")
        sys.exit(1)
    
    if not args.openai_api_key:
        logger.error("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or use --openai-api-key")
        sys.exit(1)
    
    # Parse exclusion patterns
    exclude_patterns = []
    if args.exclude:
        exclude_patterns = [p.strip() for p in args.exclude.split(",") if p.strip()]
    
    # Create generator
    generator = FirecrawlLLMsTextGenerator(
        args.firecrawl_api_key,
        args.openai_api_key,
        exclude_patterns=exclude_patterns,
        boilerplate_threshold=args.boilerplate_threshold
    )
    
    try:
        # Generate llms.txt files
        result = generator.generate_llmstxt(
            args.url,
            args.max_urls
        )
        
        # Create output directory if it doesn't exist
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Extract domain from URL for filename
        from urllib.parse import urlparse
        domain = urlparse(args.url).netloc.replace("www.", "")
        
        # Save llms.txt
        llmstxt_path = os.path.join(args.output_dir, f"{domain}-llms.txt")
        with open(llmstxt_path, "w", encoding="utf-8") as f:
            f.write(result["llmstxt"])
        logger.info(f"Saved llms.txt to {llmstxt_path}")
        
        # Save llms-full.txt if requested
        if not args.no_full_text:
            llms_fulltxt_path = os.path.join(args.output_dir, f"{domain}-llms-full.txt")
            with open(llms_fulltxt_path, "w", encoding="utf-8") as f:
                f.write(result["llms_fulltxt"])
            logger.info(f"Saved llms-full.txt to {llms_fulltxt_path}")
        
        # Print summary
        print(f"\nSuccess! Processed {result['num_urls_processed']} out of {result['num_urls_total']} URLs")
        print(f"Files saved to {args.output_dir}/")
        
    except Exception as e:
        logger.error(f"Failed to generate llms.txt: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
