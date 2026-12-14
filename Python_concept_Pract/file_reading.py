
from decimal import Decimal, InvalidOperation
import random
import time
import json
from pathlib import Path
print("\n" + "-"*50 + "Exception Handling "+ "-"*50 + "\n")

"""
Problem 1: Custom Exception Handling
Build a simple banking system.

Create the following custom exceptions:
- InsufficientBalanceError
- InvalidAmountError
- AccountNotFoundError
Create a BankAccount class with:
- deposit(amount)
- withdraw(amount)
- check_balance()
Requirements:
1. Depositing a negative or zero amount should raise InvalidAmountError.
2. Withdrawing more than the available balance should raise InsufficientBalanceError.
3. Invalid account IDs should raise AccountNotFoundError.
4. Handle these exceptions separately when performing transactions.
"""
class InsufficientBalanceError(Exception):
    def __init__(self, amount, balance, message="Insufficient balance."):
        self.amount = amount
        self.balance = balance
        super().__init__(message)


class InvalidAmountError(Exception):
    def __init__(self, amount, message="Amount must be a positive number."):
        self.amount = amount
        super().__init__(message)


class AccountNotFoundError(Exception):
    def __init__(self, account_number, message=None):
        self.account_number = account_number
        super().__init__(message or f"Account '{account_number}' not found.")

def _to_decimal(amount):
    if isinstance(amount, bool):
        raise InvalidAmountError(amount, "Boolean is not a valid amount.")
    try:
        val = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(amount, "Amount must be numeric.")
    if not val.is_finite() or val <= 0:
        raise InvalidAmountError(val, "Zero, negative, or non-finite amount is invalid.")
    return val

class BankAccount:
    def __init__(self,name,account_number,balance):
        initial = _to_decimal(balance)
        self.name = name
        self.account_number = str(account_number)
        self.balance = initial


    def deposit(self, amount):
        val = _to_decimal(amount)
        self.balance += val
        return self.balance

    
    def withdraw(self, amount):
        val = _to_decimal(amount)
        if val > self.balance:
            raise InsufficientBalanceError(
                val, self.balance, "Withdrawal amount exceeds available balance."
            )
        self.balance -= val
        return self.balance

    def check_balance(self):
        return self.balance

class Bank:
    def __init__(self):
        self._accounts = {}

    def add_account(self, account):
        self._accounts[account.account_number] = account

    def get_account(self, account_number):
        acc = self._accounts.get(str(account_number))
        if acc is None:
            raise AccountNotFoundError(account_number)
        return acc

bank = Bank()
acc1 = BankAccount("Praveen", "1234567", 345)
bank.add_account(acc1)

# 1. Account lookup check
for acc_id in ["1234567", "9999999"]:
    try:
        acct = bank.get_account(acc_id)
        print(f"Found account {acct.account_number} ({acct.name})\n")
    except AccountNotFoundError as e:
        print(f"Lookup failed: {e}\n")
# 2. Separate deposit checks
for amt in [500, -500, 0]:
    try:
        print(f"Deposit {amt} -> Balance: {acc1.deposit(amt)}\n")
    except InvalidAmountError as e:
        print(f"Deposit failed: {e}\n")

# 3. Separate withdrawal checks
for amt in [300, 2000, 0]:
    try:
        print(f"Withdraw {amt} -> Balance: {acc1.withdraw(amt)}\n")
    except InvalidAmountError as e:
        print(f"Withdrawal failed (invalid amount): {e}\n")
    except InsufficientBalanceError as e:
        print(f"Withdrawal failed (low balance): {e}\n")

print(f"Final available balance: {acc1.check_balance()}")

print("\n" + "-"*50 + "\n")

"""
Imagine you're integrating an external LLM API into your application.

Create a function called call_llm_api() that simulates an API request.

The API can produce three errors:
Error	Scenario
TimeoutError	API takes too long
PermissionError	Invalid API key
ConnectionError	Rate limit or temporary connectivity issue

Requirements:
1. Simulate these errors using random selection.
2. Handle each error separately.
3. Retry only temporary failures.
4. Do not retry invalid API keys.
5. Allow a maximum of 3 total attempts.
6. Return a successful response when the request succeeds.
"""

def call_llm_api(prompt: str, api_key: str, max_latency: float = 2.0):
    """Simulates a single LLM API call that may succeed or raise an error."""
    if not api_key or not api_key.startswith("sk-"):
        raise PermissionError("Invalid API key.")

    outcome = random.choice(["success", "timeout", "connection", "permission"])
    latency = round(random.uniform(0.2, 4.0), 2)
    if outcome == "permission":
        raise PermissionError("API key rejected by provider.")
    if outcome == "timeout" or latency > max_latency:
        raise TimeoutError(f"Request timed out after {latency}s.")
    if outcome == "connection":
        raise ConnectionError("Rate limit hit or temporary network drop.")

    return f"Response for '{prompt}' (latency={latency}s)"

def run_with_retries(prompt: str, api_key: str, max_attempts: int = 3):
    """Retries transient errors up to max_attempts; never retries PermissionError."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = call_llm_api(prompt, api_key)
            print(f"Attempt {attempt}/{max_attempts}: Succeeded.")
            return response
        except PermissionError as exc:
            # Non-retryable auth error: fail immediately
            print(f"Attempt {attempt}/{max_attempts}: Auth failed -> {exc}")
            raise
        except (TimeoutError, ConnectionError) as exc:
            print(f"Attempt {attempt}/{max_attempts}: Transient error -> {exc}")
            if attempt == max_attempts:
                raise
            time.sleep(0.2)  # Brief pause before next retry


# Example 1: Valid key with retries for transient failures
try:
    result = run_with_retries("Summarize RAG vs GraphRAG", api_key="sk-test-123", max_attempts=3)
    print("Final Result:", result)
except Exception as err:
    print("Request ultimately failed:", type(err).__name__, "-", err)

# Example 2: Invalid key fails on attempt 1 without retrying
try:
    run_with_retries("Summarize RAG vs GraphRAG", api_key="bad-key", max_attempts=3)
except PermissionError as err:
    print("Stopped immediately due to PermissionError:", err)
    

print("\n" + "-"*50 + "\n")

print("\n" + "-"*50 + "File Handling"+ "-"*50 + "\n")

"""
Problem 3: JSON-Based LLM Configuration Manager
Imagine your application stores its LLM configuration in a JSON file

Build a ConfigManager class.

Methods:
- load_config()
- save_config()
- update_config(key, value)
- get_config(key)
Requirements:
1. Load configuration from JSON.
2. Handle missing files.
3. Handle malformed JSON.
4. Update individual configuration values.
5. Save changes back to the JSON file.
6. Don't overwrite existing configuration when updating just one key.
Important: Test what happens when the JSON file doesn't exist or contains invalid JSON.
"""


class ConfigManager:
    DEFAULT_CONFIG = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.7,
        "max_tokens": 1000,
    }
    def __init__(self, file_name: str, base_dir: str = r"E:\Study\Machine-Learning\Python_concept_Pract"):
        self.file_name = file_name
        self.file_path = Path(base_dir) / file_name
        self.config: dict = {}

    def load_config(self) -> dict:
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("Top-level JSON config must be an object/dict.")
                self.config = data
        except FileNotFoundError:
            print(f"Config file not found at '{self.file_path}'. Initializing with defaults.")
            self.config = dict(self.DEFAULT_CONFIG)
            self.save_config()
        except json.JSONDecodeError as exc:
            print(f"Malformed JSON in '{self.file_path}' ({exc}). Falling back to defaults.")
            self.config = dict(self.DEFAULT_CONFIG)
        return self.config
    
    def save_config(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)
    
    def update_config(self,key : str, value):
        if not self.config and self.file_path.exists():
            self.load_config()

        self.config[key] = value
        self.save_config()
        return self.config
    
    def get_config(self, key: str, default=None):
        if not self.config:
            self.load_config()
        return self.config.get(key, default)

cm = ConfigManager("config.json")
print("Loaded:", cm.load_config())

# 2. Update a single key without losing existing settings
cm.update_config("temperature", 0.2)
print("Updated temperature:", cm.get_config("temperature"))
print("Model still intact:", cm.get_config("model"))


# 3. Malformed JSON test
bad_path = Path(r"E:\Study\Python_concept_Pract\bad_config.json")
bad_path.parent.mkdir(parents=True, exist_ok=True)
bad_path.write_text("{ model: 'broken-json', temperature: }", encoding="utf-8")

bad_cm = ConfigManager("bad_config.json")
print("After malformed JSON:", bad_cm.load_config())
print("\n" + "-"*50 + "\n")
"""
Problem 4: CSV Data Processing
Imagine you receive a CSV file containing customer information.

Build a CSV processor that:
1. Reads the CSV file.
2. Validates that all required columns exist.
3. Filters customers whose purchase amount exceeds ₹2,000.
4. Calculates the average purchase amount.
5. Writes the filtered customers to a new CSV file.
6. Handles missing files and invalid numeric values.
Try implementing this using Python's built-in csv module rather than Pandas.
"""
import csv

class CSVFileHandler:
    def __init__(self, file_name: str, base_dir: str = r"E:\Study\Machine-Learning\Python_concept_Pract"):
        self.file_name = file_name
        self.file_path = Path(base_dir) / file_name
        self.csv_data: dict = {}
        self.required_columns: list[str] = ['customer_id','name','age','purchase_amount']

    def read_csv(self):
        try:
            with open(self.file_path,newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                if reader.fieldnames is None:
                    self.csv_data = []
                    return self.csv_data
                self.csv_data = [dict(row) for row in reader]
                
        except FileNotFoundError as e:
            print(f"CSV file not found at '{self.file_path}'. Returning empty list.")
            self.csv_data = []
        return self.csv_data

    def validate_columns(self) -> bool:
        if not self.csv_data:
            print("No rows found or file could not be read; cannot validate columns.")
            return False

        present_columns = set(self.csv_data[0].keys())
        missing = [col for col in self.required_columns if col not in present_columns]
        if missing:
            print(f"Missing required columns: {missing}")
            return False

        print("All required columns are present.")
        return True
    @staticmethod
    def _parse_amount(raw_value) -> Decimal | None:
        if raw_value is None:
            return None
        cleaned = str(raw_value).strip().replace("₹", "").replace(",", "")
        if not cleaned:
            return None
        try:
            amount = Decimal(cleaned)
            return amount if amount.is_finite() else None
        except InvalidOperation:
            return None
    
    def filter_customers(self, threshold: Decimal = Decimal("2000")) -> list[dict]:
        filtered: list[dict] = []
        for row in self.csv_data:
            amount = self._parse_amount(row.get("purchase_amount"))
            if amount is None:
                print(f"Skipping row with invalid purchase_amount: {row}")
                continue
            if amount > threshold:
                filtered.append(row)
        return filtered

    def average_amount(self) -> Decimal:
        amounts: list[Decimal] = []
        for row in self.csv_data:
            amount = self._parse_amount(row.get("purchase_amount"))
            if amount is not None:
                amounts.append(amount)

        if not amounts:
            print("No valid purchase amounts found to compute average.")
            return Decimal("0")

        return sum(amounts) / Decimal(len(amounts))

    def write_to_csv(
        self,
        data: list[dict],
        file_name: str,
        base_dir: str = r"E:\Study\Machine-Learning\Python_concept_Pract",
    ) -> None:
        out_path = Path(base_dir) / file_name
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, mode="w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(
                    csvfile,
                    fieldnames=self.required_columns,
                    extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerows(data)
            print(f"Wrote {len(data)} rows to '{out_path}'.")
        except OSError as exc:
            print(f"Failed to write CSV '{out_path}': {exc}")




handler = CSVFileHandler("customers.csv")
rows = handler.read_csv()
print("Data:\n", rows)

if handler.validate_columns():
    high_spenders = handler.filter_customers(Decimal("2000"))
    print("Customers with purchase_amount > ₹2,000:\n", high_spenders)
    print("Average purchase amount:", handler.average_amount())
    handler.write_to_csv(high_spenders, "high_value_customers.csv")

print("\n" + "-"*50 + "\n")

print("\n" + "-"*50 + "Combine Everything"+ "-"*50 + "\n")
"""
Problem 5: Robust Document Processing Pipeline

This is closer to something you'd implement in an actual RAG application.

Build a document processing pipeline.

Your pipeline should:
1. Accept a file path.
2. Check whether the file exists.
3. Support .txt and .json files.
4. Read the document.
5. Validate that the content isn't empty.
6. Split the content into chunks of 500 characters.
7. Return the chunks.
Handle these situations:
- File doesn't exist.
- Unsupported file extension.
- Empty document.
- Invalid JSON.
- File permission errors.
Create custom exceptions wherever appropriate.
"""
class UnsupportedFileTypeError(Exception):
    """Raised when a file extension is not supported."""
class EmptyDocumentError(Exception):
    """Raised when the document has no text content after loading."""

class DocumentProcessor:
    def __init__(
        self,
        file_name: str,
        base_dir: str = r"E:\Study\Machine-Learning\Python_concept_Pract",
        chunk_size: int = 500,
    ):
        self.file_name = file_name
        self.file_path = Path(base_dir) / file_name
        self.chunk_size = chunk_size
        

    def _validate_file(self) -> None:
        if not self.file_path.exists() or not self.file_path.is_file():
            raise FileNotFoundError(f"File not found: '{self.file_path}'")

        ext = self.file_path.suffix.lower()
        if ext not in {".txt", ".json"}:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{ext}'. Only .txt and .json files are accepted."
            )

    def _read_raw_text(self):
        ext = self.file_path.suffix.lower() 
        try:
            with open(self.file_path, mode="r", encoding="utf-8") as f:
                if ext == ".txt":
                    return f.read()
                # ext == ".json"
                data = json.load(f)
                return json.dumps(data, ensure_ascii=False, indent=2)
        except PermissionError as exc:
            raise PermissionError(f"Permission denied while reading '{self.file_path}'") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{self.file_path}': {exc}") from exc

    def _chunk_text(self,text: str):
        return [
            text[i : i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size)
        ]

    def process(self) -> list[str]:
        self._validate_file()
        content = self._read_raw_text()
        if not content or not content.strip():
            raise EmptyDocumentError(f"Document '{self.file_path}' is empty.")
        return self._chunk_text(content)
        

processor = DocumentProcessor("text_file.txt")
try:
    chunks = processor.process()
    print(f"Created {len(chunks)} chunks.")
    for idx, chunk in enumerate(chunks, start=1):
        print(f"--- Chunk {idx} (len={len(chunk)}) ---")
        print(chunk[:100])
except (FileNotFoundError, UnsupportedFileTypeError, EmptyDocumentError, PermissionError, ValueError) as err:
    print(f"Pipeline error ({type(err).__name__}): {err}")

print("\n" + "-"*50 + "\n")