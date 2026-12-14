
from abc import ABC, abstractmethod
from decimal import Decimal, InvalidOperation
import re
import uuid
"""
Problem 1 – Employee Management System
You're developing an employee management system for a company.

Create a Python program that manages employee information.

Requirements:
1. Create an Employee class.
2. Each employee should have:
   - Employee ID
   - Name
   - Department
   - Salary
3. Initialize these attributes when creating an employee.
4. Create a method to display employee details.
5. Create a method to calculate the annual salary.
6. Create multiple employee objects.
7. Display their details independently.
8. Create a method that increases an employee's salary by a given percentage
"""


class Employee:
    def __init__(self,emp_id,name,department,salary,percent):
        self.emp_id = emp_id
        self.name = name
        self.department = department
        self.salary = salary
        self.percent = percent

    def show_details(self):
        print(f"Employee ID   : {self.emp_id}")
        print(f"Name          : {self.name}")
        print(f"Department    : {self.department}")
        print(f"Monthly Salary: ₹{self.salary}")
        print(f"Salary after increment : ₹{self.increment_salary()}")
        print(f"Annual Salary : ₹{self.calculate_annual_salary()}")
        print("-" * 30)

    def calculate_annual_salary(self):
        return self.salary*12

    def increment_salary(self):
        self.salary += self.salary * (self.percent / 100)
        return self.salary

# Step 6: Create multiple employee objects
emp1 = Employee("E101", "Rahul", "AI", 35000,30)
emp2 = Employee("E102", "Priya", "HR", 45000,20)
emp3 = Employee("E103", "Aman", "Engineering", 55000,10)


# Step 7: Display their details independently
emp1.show_details()
emp2.show_details()
emp3.show_details()

print("\n" + "-"*50 + "\n")
"""
Problem 2 – Bank Account Management

Create a BankAccount class.

Requirements:
- Account holder name.
- Account number.
- Current balance.
- Deposit money.
- Withdraw money.
- Check account balance.
Additional conditions:
- Prevent withdrawals exceeding the available balance.
- Prevent negative deposits.
- Prevent invalid withdrawal amounts.
Challenge: Users shouldn't be able to modify the account balance directly. Design your implementation accordingly.
"""

class BankAccount:
    def __init__(self,name,act_num,balance):
        self.name = name
        self.act_num = act_num
        self.__balance = balance  ## mangling

    @property
    def balance(self):
        return self.__balance

    def check_balance(self):
        print(f"Your current balance is : ,₹{self.__balance}")
        return self.__balance

    def deposit_money(self,amount):
        if amount <= 0:
            print("Alert: Deposit amount must be greater than ₹0.")
            return
        self.__balance += amount
        print(f"Your current balance after deposite is : ,₹{self.__balance}")

    def withdraw_money(self,amount):
        if amount <= 0:
            print("Alert: Withdrawal amount must be greater than ₹0.")
            return
        if amount > self.__balance:
            print("Alert: Insufficient balance!")
            return

        self.__balance -= amount
        return self.__balance



# Testing the implementation
acc = BankAccount("Akash", "ACC101", 5000)

acc.deposit_money(2000)     
acc.deposit_money(-500)     
acc.withdraw_money(-100)    
acc.withdraw_money(10000)
acc.withdraw_money(1500)   

# Trying to modify balance directly:
acc.check_balance()

try:
    acc.balance = 999999
except AttributeError as e:
    print(f"Blocked direct modification (AttributeError): {e}")

print("\n" + "-"*50 + "\n")

"""
Problem 3 – Employee Salary Management

Extend your employee management system.

Requirements:
- Maintain a company-wide employee count.
- Maintain a common company name.
- Create a method to update the company name.
- Create a method to display total employees.
- Ensure individual employees have independent salaries.
Challenge: Decide which attributes belong to individual objects and which belong to the class itself.
"""
class Employee:
    # Class attributes (shared across all employees)
    company_name = "TechCorp India"
    employee_count = 0
    def __init__(self,emp_id,name,department,salary,percent):
        self.emp_id = emp_id
        self.name = name
        self.department = department
        self.salary = salary
        self.percent = percent

        Employee.employee_count += 1

    def show_details(self):
        print(f"Employee ID   : {self.emp_id}")
        print(f"Name          : {self.name}")
        print(f"Department    : {self.department}")
        print(f"Monthly Salary: ₹{self.salary}")
        print(f"Salary after increment : ₹{self.increment_salary()}")
        print(f"Annual Salary : ₹{self.calculate_annual_salary()}")
        print("-" * 30)

    def calculate_annual_salary(self):
        return self.salary*12

    def increment_salary(self):
        self.salary += self.salary * (self.percent / 100)
        return self.salary

    @classmethod
    def update_company_name(cls, new_name):
        cls.company_name = new_name
        print(f"Company name updated to: {cls.company_name}")

    @classmethod
    def total_employees(cls):
        print(f"Total employees in {cls.company_name}: {cls.employee_count}")
        return cls.employee_count


# 1. Create individual employees with independent salaries
emp1 = Employee("E101", "Rahul", "AI", 35000,10)
emp2 = Employee("E102", "Priya", "Engineering", 55000,20)

# 2. Check total employees
Employee.total_employees()  # Output: Total employees in TechCorp India: 2

# 3. Update company name once — reflects across all employees
Employee.update_company_name("NextGen AI Labs")

emp1.show_details()
emp2.show_details()

print("\n" + "-"*50 + "\n")

"""
Problem 4 – Company Role Management

Create a system with different employee roles:
- Developer
- Manager
- Data Scientist
Requirements:
- Each role should have its own responsibilities.
- Each role should have a method called work().
- Calling work() should produce different outputs depending on the employee's role.
- Reuse common employee information instead of duplicating it.
"""

class Developer(Employee):
    def __init__(self, emp_id, name, salary,percent, programming_language, responsibility="Building scalable backend APIs"):
        # Reuse Employee's __init__ for common attributes
        super().__init__(emp_id, name, department="Engineering", salary=salary,percent=percent)
        self.programming_language = programming_language
        self.responsibility = responsibility

    def work(self):
        print(f"Developer {self.name} ({self.programming_language}): {self.responsibility}.")

class Manager(Employee):
    def __init__(self, emp_id, name, department, salary,percent, team_size, responsibility="Sprint planning and team delivery"):
        super().__init__(emp_id, name, department, salary,percent)
        self.team_size = team_size
        self.responsibility = responsibility

    def work(self):
        print(f"Manager {self.name} (Team of {self.team_size}): {self.responsibility}.")

class DataScientist(Employee):
    def __init__(self, emp_id, name, salary,percent, focus_area, responsibility="Training and evaluating ML/LLM models"):
        super().__init__(emp_id, name, department="AI & Data Science", salary=salary,percent=percent)
        self.focus_area = focus_area
        self.responsibility = responsibility

    def work(self):
        print(f"Data Scientist {self.name} ({self.focus_area}): {self.responsibility}.")

# --- Testing Inheritance & Polymorphism ---
dev = Developer("E101", "Rahul", 50000,10, "Python & FastAPI")
mgr = Manager("E102", "Priya", "Engineering", 80000,20, team_size=8)
ds = DataScientist("E103", "Akash", 75000,30, "RAG & Computer Vision")

# Polymorphism in action: same method call, different behavior per role
team = [dev, mgr, ds]
for member in team:
    member.work()          # Overridden in each child class
    member.show_details()  # Inherited from Employee
    print("-" * 50)

print(f"Total Company Employees: {Employee.employee_count}")
print("\n" + "-"*50 + "\n")


"""
Problem 5 – Payment Processing System

Build a payment processing system supporting:
- Credit Card
- UPI
- Net Banking
Requirements:
1. Each payment method must implement a payment operation.
2. Each payment method should have its own processing logic.
3. The main payment processor should work with different payment methods without needing to know their internal implementation.
4. Reject invalid payment amounts.
5. Handle payment failures.
Challenge: Design this so adding a new payment method doesn't require rewriting the main payment processor.
"""
def parse_valid_amount(value) -> Decimal | None:
    """Convert and validate that amount is a finite, positive Decimal (up to 2 decimal places)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None

    if not amount.is_finite() or amount <= Decimal("0"):
        return None

    # Optional: reject sub-paisa precision (more than 2 decimal places)
    if amount.as_tuple().exponent < -2:
        return None

    return amount

class PaymentMethod(ABC):
    @abstractmethod
    def pay(self, amount: float) -> bool:
        pass

# 2. Concrete Payment Methods (each has its own internal logic & failure cases)
class CreditCard(PaymentMethod):
    def __init__(self, card_number: str, card_holder: str, credit_limit: str | int | Decimal):
        digits_only = re.sub(r"[\s-]", "", card_number)
        if not digits_only.isdigit() or not (13 <= len(digits_only) <= 19):
            raise ValueError("Invalid credit card number format.")

        parsed_limit = parse_valid_amount(credit_limit)
        if parsed_limit is None:
            raise ValueError("Credit limit must be a finite positive amount.")

        self.masked_card = f"****-{digits_only[-4:]}"
        self.payment_token = f"tok_{uuid.uuid4().hex[:12]}"
        self.card_holder = card_holder
        self.credit_limit = parsed_limit  # <-- Must be parsed_limit (Decimal), NOT credit_limit (str)

    def pay(self, amount: float) -> bool:
        if amount > self.credit_limit:
            print(f"[Credit Card] Failed: ₹{amount} exceeds available limit of ₹{self.credit_limit}.")
            return False
        self.credit_limit -= amount
        print(f"[Credit Card] Paid ₹{amount:.2f} via {self.masked_card} ({self.card_holder}) [Token: {self.payment_token}].")
        return True     


class UPI(PaymentMethod):
    # Standard UPI VPA pattern: handle@psp (no domain dots, valid handle characters)
    UPI_PATTERN = re.compile(r"^[a-zA-Z0-9._-]{2,256}@[a-zA-Z]{2,64}$")
    MAX_TXN_LIMIT = Decimal("100000.00")
    def __init__(self, upi_id: str):
        self.upi_id = upi_id.strip()

    def pay(self, amount: float) -> bool:
        if not self.UPI_PATTERN.match(self.upi_id):
            print(f"[UPI] Failed: Invalid UPI VPA format '{self.upi_id}'.")
            return False
        if amount > self.MAX_TXN_LIMIT:
            print(f"[UPI] Failed: ₹{amount:.2f} exceeds ₹{self.MAX_TXN_LIMIT:.2f} UPI limit.")
            return False
        print(f"[UPI] Paid ₹{amount:.2f} via {self.upi_id}.")
        return True

class NetBanking(PaymentMethod):
    def __init__(self, bank_name: str, account_number: str, balance: float):
        if not account_number.isdigit() or len(account_number) < 9:
            raise ValueError("Invalid bank account number.")

        parsed_balance = parse_valid_amount(balance)
        if parsed_balance is None:
            raise ValueError("Initial balance must be a finite positive amount.")

        self.bank_name = bank_name
        self.masked_account = f"XXXX{account_number[-4:]}"
        self.balance = parsed_balance

    def pay(self, amount: float) -> bool:
        if amount > self.balance:
            print(f"[Net Banking] Failed: Insufficient funds in {self.bank_name} account.")
            return False
        self.balance -= amount
        print(f"[Net Banking] Paid ₹{amount:.2f} via {self.bank_name} ({self.masked_account}).")
        return True

class PaymentProcessor:
    def process_payment(self, method: PaymentMethod, amount: float) -> bool:
        # Ensure the passed object follows the PaymentMethod contract
        if not isinstance(method, PaymentMethod):
            print("[Processor] Error: Unsupported payment method.")
            return False

        valid_amount = parse_valid_amount(amount)
        if valid_amount is None:
            print(f"[Processor] Rejected: Invalid payment amount ({amount!r}). Must be a finite positive number.\n")
            return False
        
        print(f"Processing payment of ₹{valid_amount:.2f}...")
        success = method.pay(valid_amount)

        if success:
            print("Status: Payment Successful!\n")
        else:
            print("Status: Payment Failed. Please try another method.\n")
        return success

# --- Testing Edge Cases & Valid Flows ---
processor = PaymentProcessor()

cc = CreditCard("4111-2222-3333-4444", "Akash Sharma", credit_limit="50000.00")
upi_valid = UPI("akash.sharma@okicici")
upi_bad = UPI("akash@gmail.com")  # Looks like an email, not a valid UPI VPA
net_banking = NetBanking("HDFC Bank", "9876543210", balance="25000.50")

processor.process_payment(cc, "12000.75")          # Succeeds (exact Decimal math)
processor.process_payment(upi_valid, 2500)         # Succeeds
processor.process_payment(upi_bad, 500)            # Fails VPA regex check
processor.process_payment(net_banking, "15000.25") # Succeeds (remaining balance: ₹10000.25)
processor.process_payment(upi_valid, float("nan")) # Rejected cleanly
processor.process_payment(upi_valid, float("inf")) # Rejected cleanly
processor.process_payment(upi_valid, True)         # Rejected cleanly (bool trap avoided)

print("\n" + "-"*50 + "\n")

"""
Problem 6 – LLM Model Management System
Imagine you're building a system that manages different LLM providers.

Your system should support:
- OpenAI models
- Groq models
- Hugging Face models
Requirements
1. Create a common base class called LLMProvider.
2. Each provider should have a generate_response(prompt) method.
3. Each provider should implement its own response-generation logic (you can simulate responses; no API calls needed).
4. Create an LLMManager class that accepts any provider.
5. The manager should generate responses without knowing which provider is being used.
6. Add a method to switch providers at runtime.
7. Handle invalid providers.
Additional challenge:

Add a get_model_info() method that returns the provider name and model name.
"""


class LLMProvider(ABC):
    def __init__(self, provider_name: str, model_name: str):
        if not model_name or not model_name.strip():
            raise ValueError("Model name cannot be empty.")
        self.provider_name = provider_name
        self.model_name = model_name.strip()

    @abstractmethod
    def generate_response(self, prompt: str) -> str:
        pass

    # Additional Challenge: Returns provider name and model name
    def get_model_info(self) -> dict[str, str]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
        }


# 2. Concrete Provider Implementations
class OpenAI(LLMProvider):
    def __init__(self, model_name: str = "gpt-4o"):
        super().__init__(provider_name="OpenAI", model_name=model_name)

    def generate_response(self, prompt: str) -> str:
        return f"[OpenAI | {self.model_name}] Response to '{prompt}': Structured reasoning output."

    

class Groq(LLMProvider):
    def __init__(self, model_name: str = "llama-3.3-70b-versatile"):
        super().__init__(provider_name="Groq", model_name=model_name)

    def generate_response(self, prompt: str) -> str:
        return f"[Groq | {self.model_name}] Ultra-fast response to '{prompt}': Low-latency inference output."
    
class HuggingFace(LLMProvider):
    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.3"):
        super().__init__(provider_name="HuggingFace", model_name=model_name)

    def generate_response(self, prompt: str) -> str:
        return f"[HuggingFace | {self.model_name}] Local/open-weights response to '{prompt}': Tokenized output."
    
class LLMManager:
    def __init__(self, provider: LLMProvider):
        if not isinstance(provider, LLMProvider):
            raise TypeError("provider must be an instance of LLMProvider.")
        self.provider = provider

    def switch_provider(self, new_provider: LLMProvider) -> None:
        if not isinstance(new_provider, LLMProvider):
            raise TypeError(
                f"Invalid provider '{type(new_provider).__name__}'. Expected an LLMProvider subclass."
            )
        self.provider = new_provider
        info = self.provider.get_model_info()
        print(f"Active provider set to: {info['provider']} ({info['model']})")

    def get_model_info(self) -> dict[str, str]:
        return self.provider.get_model_info()
    def set_provider(self, provider: LLMProvider) -> None:
        if not isinstance(provider, LLMProvider):
            raise TypeError("provider must be an instance of LLMProvider.")
        self.provider = provider

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        # Manager calls the unified interface without knowing which provider is active
        return self.provider.generate_response(prompt.strip())

# --- Testing the System ---
openai_llm = OpenAI("gpt-4o-mini")
groq_llm = Groq("llama-3.3-70b-versatile")
hf_llm = HuggingFace("Qwen/Qwen2.5-7B-Instruct")

# Initialize with OpenAI
manager = LLMManager(openai_llm)
print("Info:", manager.get_model_info())
print(manager.generate("Summarize this document."), "\n")

# Requirement 6: Switch provider at runtime
manager.switch_provider(groq_llm)
print("Info:", manager.get_model_info())
print(manager.generate("Summarize this document."), "\n")

manager.switch_provider(hf_llm)
print("Info:", manager.get_model_info())
print(manager.generate("Summarize this document."), "\n")

# Requirement 7: Handle invalid providers cleanly
for invalid in ["openai", 123, None]:
    try:
        manager.switch_provider(invalid)
    except TypeError as e:
        print(f"Caught invalid provider error: {e}")
print("\n" + "-"*50 + "\n")



"""calculator -> using Dunder methods"""

class Calculator:
    def __init__(self,value):
        self.value = value

    def __add__(self, other):
        return Calculator(self.value + other.value)
          
    def __sub__(self, other):
        return Calculator(self.value - other.value)
          
    def __truediv__(self, other):
        return Calculator(self.value / other.value)

    def __floordiv__(self,other):
        return Calculator(self.value // other.value)

    def __mod__(self,other):
        return Calculator(self.value % other.value)

    def __repr__(self):
        return f"Calculator({self.value})"      


m1 = Calculator(2000)
m2 = Calculator(500)

print(m1+m2)
print(m1-m2)
print(m1/m2)
print(m1//m2)
print(m1%m2)