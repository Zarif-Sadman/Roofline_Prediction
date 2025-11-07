import os
from pathlib import Path
from typing import List, Dict
import json
import tiktoken


class CUDAConcatenator:
    """
    Concatenates CUDA source files from benchmark programs.
    Uses tiktoken for accurate token counting.
    """

    def __init__(
        self,
        src_dir: str = "/home/cc/zs/HecBench_CUDA/src",
        output_dir: str = "/home/cc/zs/HecBench_CUDA/dataset_pruning/concatenated_cuda_sources_from_src_8k",
        token_limit: int = 8000,
        tokenizer_model: str = "gpt-4o-mini",
    ):
        """
        Initialize the concatenator.
        """
        self.src_dir = Path(src_dir)
        self.output_dir = Path(output_dir)
        self.token_limit = token_limit

        self.leq_dir = self.output_dir / "tokens_leq_8k"
        self.gt_dir = self.output_dir / "tokens_gt_8k"
        self.leq_dir.mkdir(parents=True, exist_ok=True)
        self.gt_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.tokenizer = tiktoken.encoding_for_model(tokenizer_model)
            print(f"✓ Using tiktoken with {tokenizer_model} tokenizer")
        except Exception as e:
            print(f"ERROR: Could not initialize tiktoken: {e}")
            print("Install with: pip install tiktoken")
            raise

        self.source_extensions = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".c"}
        self.processed_programs: List[Dict] = []

    def count_tokens(self, text: str) -> int:
        """
        Count tokens using tiktoken.
        """
        return len(self.tokenizer.encode(text))

    def find_cuda_folders(self) -> List[Path]:
        """
        Find all *-cuda folders within the src directory.
        """
        if not self.src_dir.exists():
            print(f"ERROR: Source directory '{self.src_dir}' does not exist!")
            return []

        cuda_folders = [
            item for item in self.src_dir.iterdir()
            if item.is_dir() and item.name.endswith("-cuda")
        ]
        cuda_folders.sort()

        print(f"Found {len(cuda_folders)} CUDA folders in {self.src_dir}")
        return cuda_folders

    def get_source_files(self, cuda_folder: Path) -> List[Path]:
        """
        Get all source files from a CUDA folder.
        """
        source_files: List[Path] = []
        for ext in self.source_extensions:
            source_files.extend(cuda_folder.rglob(f"*{ext}"))
        source_files.sort()
        return source_files

    def concatenate_sources(self, source_files: List[Path], program_name: str) -> str:
        """
        Concatenate all source files into a single string.
        """
        parts = []

        header = (
            "=" * 80
            + f"\nPROGRAM: {program_name}\n"
            + f"SOURCE FILES: {len(source_files)}\n"
            + "=" * 80
            + "\n\n"
        )
        parts.append(header)

        for i, source_file in enumerate(source_files, 1):
            try:
                with open(source_file, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                # Relative to the CUDA folder to keep paths clean
                rel_path = source_file.relative_to(source_file.parents[1]) \
                    if source_file.is_relative_to(source_file.parents[1]) \
                    else source_file.name

                file_header = (
                    "\n" + "/" * 80 + "\n"
                    f"// FILE {i}/{len(source_files)}: {source_file.name}\n"
                    f"// RELATIVE PATH: {rel_path}\n"
                    + "/" * 80
                    + "\n\n"
                )
                parts.append(file_header)
                parts.append(content)
                parts.append("\n\n")
            except Exception as e:
                error_msg = f"// ERROR reading {source_file}: {e}\n\n"
                parts.append(error_msg)
                print(f"  WARNING: Could not read {source_file}: {e}")

        return "".join(parts)

    def process_cuda_folder(self, cuda_folder: Path) -> Dict:
        """
        Process a single CUDA folder.
        """
        program_name = cuda_folder.name
        print(f"\nProcessing: {program_name}")

        source_files = self.get_source_files(cuda_folder)
        if not source_files:
            print(f"  WARNING: No source files found in {program_name}")
            return {
                "name": program_name,
                "path": str(cuda_folder),
                "source_files_count": 0,
                "status": "no_sources",
                "output_file": None,
                "within_token_limit": False,
            }

        print(f"  Found {len(source_files)} source files")
        for sf in source_files:
            print(f"    - {sf.name}")

        concatenated_code = self.concatenate_sources(source_files, program_name)
        token_count = self.count_tokens(concatenated_code)
        within_limit = token_count <= self.token_limit

        char_count = len(concatenated_code)
        line_count = concatenated_code.count("\n")

        print("  Statistics:")
        print(f"    - Characters: {char_count:,}")
        print(f"    - Lines: {line_count:,}")
        print(f"    - Tokens: {token_count:,}")
        print(
            f"    - Within {self.token_limit} limit: "
            f"{'✓ YES' if within_limit else '✗ NO'}"
        )

        output_dir = self.leq_dir if within_limit else self.gt_dir
        output_filename = f"{program_name}_concatenated.cu"
        output_path = output_dir / output_filename

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(concatenated_code)
            print(f"  Saved to: {output_path}")
            status = "success"
        except Exception as e:
            print(f"  ERROR saving file: {e}")
            status = "save_error"
            output_path = None

        return {
            "name": program_name,
            "path": str(cuda_folder),
            "source_files": [str(sf.relative_to(cuda_folder)) for sf in source_files],
            "source_files_count": len(source_files),
            "character_count": char_count,
            "line_count": line_count,
            "token_count": token_count,
            "within_token_limit": within_limit,
            "output_file": str(output_path) if output_path else None,
            "status": status,
        }

    def process_all(self) -> List[Dict]:
        """
        Process all CUDA folders in src directory.
        """
        print("\nCUDA Source Concatenator")
        print("=" * 80)
        print(f"Source directory: {self.src_dir.absolute()}")
        print(f"Output directory: {self.output_dir.absolute()}")
        print(f"Token limit: {self.token_limit}")
        print("=" * 80)

        cuda_folders = self.find_cuda_folders()
        if not cuda_folders:
            print("\nNo CUDA folders found!")
            return []

        results: List[Dict] = []
        for i, cuda_folder in enumerate(cuda_folders, 1):
            print(f"\n[{i}/{len(cuda_folders)}] " + "=" * 70)
            result = self.process_cuda_folder(cuda_folder)
            results.append(result)

        self.processed_programs = results

        print("\n" + "=" * 80)
        print("PROCESSING COMPLETE")
        print("=" * 80)

        successful = sum(1 for r in results if r["status"] == "success")
        failed = len(results) - successful

        print("\nSummary:")
        print(f"  Total programs: {len(results)}")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")

        if successful > 0:
            successful_programs = [r for r in results if r["status"] == "success"]
            total_tokens = sum(r["token_count"] for r in successful_programs)
            avg_tokens = total_tokens / successful
            max_tokens = max(r["token_count"] for r in successful_programs)
            min_tokens = min(r["token_count"] for r in successful_programs)
            within_limit = sum(
                1 for r in successful_programs if r["within_token_limit"]
            )

            print("\nToken Statistics:")
            print(f"  Total tokens: {total_tokens:,}")
            print(f"  Average tokens per program: {avg_tokens:,.0f}")
            print(f"  Max tokens: {max_tokens:,}")
            print(f"  Min tokens: {min_tokens:,}")
            print("\nToken Limit Filtering:")
            print(
                f"  Within {self.token_limit} limit: "
                f"{within_limit}/{successful} ({within_limit/successful*100:.1f}%)"
            )
            print(
                f"  Exceeding limit: "
                f"{successful - within_limit}/{successful} "
                f"({(successful-within_limit)/successful*100:.1f}%)"
            )

        return results

    def save_metadata(self, filename: str = "concatenation_metadata.json"):
        """
        Save processing metadata to JSON file.
        """
        metadata_path = self.output_dir / filename

        metadata = {
            "source_directory": str(self.src_dir.absolute()),
            "output_directory": str(self.output_dir.absolute()),
            "total_programs": len(self.processed_programs),
            "token_limit": self.token_limit,
            "tokenizer": "tiktoken (gpt-4o-mini)",
            "source_extensions": list(self.source_extensions),
            "programs": self.processed_programs,
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"\nMetadata saved to: {metadata_path}")

    def filter_by_token_limit(self) -> List[Dict]:
        """
        Get programs within token limit.
        """
        filtered = [
            p
            for p in self.processed_programs
            if p["status"] == "success" and p["within_token_limit"]
        ]
        print("\nFiltered Programs:")
        print(
            f"  Total within {self.token_limit} token limit: {len(filtered)}"
        )
        return filtered


def main():
    """
    Execute the concatenation process.
    """
    SRC_DIR = "/home/cc/zs/HecBench_CUDA/src"
    OUTPUT_DIR = "/home/cc/zs/HecBench_CUDA/dataset_pruning/concatenated_cuda_sources_from_src_8k"
    TOKEN_LIMIT = 8000

    print("\nCUDA Source Code Concatenator")
    print("=" * 80)

    concatenator = CUDAConcatenator(
        src_dir=SRC_DIR,
        output_dir=OUTPUT_DIR,
        token_limit=TOKEN_LIMIT,
        tokenizer_model="gpt-4o-mini",
    )

    results = concatenator.process_all()
    if results:
        concatenator.save_metadata()
        concatenator.filter_by_token_limit()

    print("\n" + "=" * 80)
    print("Processing complete.")
    print(f"Output directory: {concatenator.output_dir.absolute()}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
