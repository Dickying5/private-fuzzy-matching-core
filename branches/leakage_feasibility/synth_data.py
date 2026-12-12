"""Synthetic multilingual multi-attribute population for the leakage feasibility study.

The original Fused Multilingual 10K benchmark (real SAGE names + synthetic
DOB/city/phone) is not part of this export, so this module generates a stand-in
population with the same schema. Names are romanized combinations drawn from
several naming traditions; DOB, city and phone are synthetic, as in the
original benchmark. The attack under test targets the exact-attribute blocks
and the name block of Round-1 centroids, so what matters most here is the
cardinality of each attribute (DOB ~ tens of thousands of values, phone ~
unique, city ~ hundreds with a skewed distribution), not name realism.
"""

from __future__ import annotations

import datetime as _dt
import random
from dataclasses import dataclass

NAME_GROUPS: dict[str, tuple[list[str], list[str]]] = {
    "mandarin": (
        "Wang Li Zhang Liu Chen Yang Huang Zhao Wu Zhou Xu Sun Ma Zhu Hu Guo He Gao Lin Luo "
        "Zheng Liang Xie Song Tang Han Feng Deng Cao Peng Zeng Xiao Tian Dong Yuan Pan Cai Jiang Yu Du".split(),
        "Wei Fang Na Min Jing Lei Qiang Jun Yang Yong Yan Jie Tao Ming Chao Xiu Hua Ping Gang Hui "
        "Xin Bin Lan Hong Juan Ling Feng Yu Hao Rui Zhen Kai Dan Ting Shu Qing Bo Lu Fei".split(),
    ),
    "cantonese": (
        "Chan Wong Leung Lee Cheung Lau Ng Ho Tsang Lam Yip Tang Kwok Chow Choi Mak Fung Lo Tse Yeung "
        "Siu Kwan Chu Law Poon Hui Tam Lai Ip Cheng Au Fong Ma Pang Shek Kong Sze Wan Yuen Tong".split(),
        "Ka Wai Siu Ming Chi Kin Man Ho Wing Yan Kwok Hung Tak Fai Kit Lok Yee Sum Pui Shan "
        "Hoi Ching Mei Ling Wah Kei Yiu Chun Fung Lun Kam Kwan Tsz Hei Long Nga Sze Wun Mo Yat".split(),
    ),
    "arabic": (
        "Al-Sayed Haddad Khalil Hassan Hussein Ibrahim Mansour Nasser Saleh Youssef Abdullah Rahman "
        "Al-Masri Farouk Karim Aziz Hamdan Qasim Bakr Darwish Salem Najjar Shami Tamimi Zaki Othman "
        "Al-Harbi Al-Qahtani Al-Rashid Fakhoury Habib Jaber Sabbagh Khoury Bitar Hariri Murad Suleiman Taha Amin".split(),
        "Mohammed Ahmed Ali Omar Khalid Yusuf Hassan Ibrahim Mustafa Tariq Fatima Aisha Mariam Layla "
        "Noor Zainab Hamza Bilal Samir Nabil Rania Huda Salma Yasmin Karim Walid Faisal Majid Nadia "
        "Rashid Amira Hiba Sami Ziad Adel Jamal Lina Dina Rami Malik".split(),
    ),
    "hispanic": (
        "Garcia Rodriguez Martinez Hernandez Lopez Gonzalez Perez Sanchez Ramirez Torres Flores Rivera "
        "Gomez Diaz Cruz Morales Reyes Gutierrez Ortiz Chavez Ramos Ruiz Alvarez Mendoza Castillo Jimenez "
        "Moreno Romero Herrera Medina Aguilar Vargas Castro Guzman Fernandez Vasquez Silva Rojas Navarro Molina".split(),
        "Jose Juan Luis Carlos Jorge Miguel Pedro Manuel Francisco Javier Maria Carmen Ana Laura Rosa "
        "Isabel Elena Lucia Sofia Paula Diego Andres Pablo Alejandro Fernando Ricardo Sergio Raul Marta "
        "Teresa Pilar Beatriz Cristina Gabriela Daniela Valeria Mateo Santiago Emilio Hugo".split(),
    ),
    "anglo": (
        "Smith Johnson Williams Brown Jones Miller Davis Wilson Anderson Taylor Thomas Moore Jackson Martin "
        "Thompson White Harris Clark Lewis Robinson Walker Young Allen King Wright Scott Green Baker Adams "
        "Nelson Hill Campbell Mitchell Roberts Carter Phillips Evans Turner Parker Collins".split(),
        "James John Robert Michael William David Richard Joseph Thomas Charles Mary Patricia Jennifer "
        "Linda Elizabeth Barbara Susan Jessica Sarah Karen Daniel Matthew Anthony Mark Paul Steven Andrew "
        "Emily Emma Olivia Hannah Grace Chloe Lucy Oliver Henry George Jack Harry Alice".split(),
    ),
    "slavic": (
        "Ivanov Smirnov Kuznetsov Popov Vasiliev Petrov Sokolov Mikhailov Novikov Fedorov Morozov Volkov "
        "Alekseev Lebedev Semenov Egorov Pavlov Kozlov Stepanov Nikolaev Orlov Andreev Makarov Nikitin "
        "Zakharov Zaitsev Soloviev Borisov Yakovlev Grigoriev Romanov Vorobiev Sergeev Kovalenko Shevchenko "
        "Bondarenko Tkachenko Kravchenko Melnyk Boyko".split(),
        "Alexander Sergei Dmitri Andrei Alexei Maxim Ivan Mikhail Nikolai Vladimir Yuri Oleg Igor Pavel "
        "Anna Olga Elena Natalia Tatiana Irina Svetlana Yulia Ekaterina Maria Anastasia Daria Viktor "
        "Boris Gennady Konstantin Roman Artem Kirill Denis Ludmila Galina Vera Nadezhda Polina Ksenia".split(),
    ),
    "vietnamese": (
        "Nguyen Tran Le Pham Hoang Huynh Phan Vu Vo Dang Bui Do Ho Ngo Duong Ly Truong Dinh Lam Mai "
        "Trinh Doan Luong Cao Ha Quach Kieu Ta Thai Tang Vuong Chau Lu Diep Giang Khuc Ong Quan Thach Ton".split(),
        "Anh Minh Huong Linh Lan Thao Trang Hoa Mai Ngoc Tuan Hung Dung Long Nam Quang Thanh Hai Son "
        "Phuong Thu Ha Van Hieu Khanh Duc Binh Cuong Hanh Yen Nhung Tam Vy Bao Khoa Phuc Trung Tien Loan".split(),
    ),
    "south_asian": (
        "Sharma Patel Singh Kumar Gupta Shah Mehta Reddy Rao Iyer Nair Menon Das Bose Chatterjee Banerjee "
        "Mukherjee Joshi Desai Kapoor Malhotra Chopra Verma Agarwal Jain Pillai Naidu Kulkarni Pandey Mishra "
        "Tiwari Saxena Bhat Chowdhury Ghosh Sen Dutta Khan Qureshi Siddiqui".split(),
        "Rahul Amit Sanjay Vijay Rajesh Suresh Anil Deepak Arjun Rohan Priya Anjali Pooja Neha Kavita "
        "Sunita Lakshmi Divya Meera Asha Vikram Arun Manoj Ravi Kiran Nikhil Aditya Sneha Swati Rekha "
        "Geeta Shreya Ananya Ishaan Karan Varun Farhan Imran Ayesha Sana".split(),
    ),
}

# 161 cities; a Zipf-like weight is assigned by list position.
CITIES = [
    'London', 'Hong Kong', 'Shanghai', 'Beijing', 'Singapore', 'Dubai', 'New York', 'Paris',
    'Tokyo', 'Mumbai', 'Delhi', 'Karachi', 'Lagos', 'Cairo', 'Istanbul', 'Moscow',
    'Sao Paulo', 'Mexico City', 'Buenos Aires', 'Jakarta', 'Manila', 'Bangkok', 'Seoul', 'Taipei',
    'Kuala Lumpur', 'Ho Chi Minh City', 'Hanoi', 'Shenzhen', 'Guangzhou', 'Chengdu', 'Wuhan', 'Riyadh',
    'Jeddah', 'Doha', 'Abu Dhabi', 'Kuwait City', 'Muscat', 'Amman', 'Beirut', 'Baghdad',
    'Tehran', 'Lahore', 'Dhaka', 'Kolkata', 'Chennai', 'Bangalore', 'Hyderabad', 'Pune',
    'Colombo', 'Kathmandu', 'Yangon', 'Phnom Penh', 'Madrid', 'Barcelona', 'Lisbon', 'Rome',
    'Milan', 'Berlin', 'Frankfurt', 'Munich', 'Hamburg', 'Vienna', 'Zurich', 'Geneva',
    'Brussels', 'Amsterdam', 'Rotterdam', 'Copenhagen', 'Stockholm', 'Oslo', 'Helsinki', 'Warsaw',
    'Prague', 'Budapest', 'Bucharest', 'Sofia', 'Athens', 'Kyiv', 'Minsk', 'Saint Petersburg',
    'Almaty', 'Tashkent', 'Baku', 'Tbilisi', 'Yerevan', 'Toronto', 'Vancouver', 'Montreal',
    'Chicago', 'Los Angeles', 'San Francisco', 'Houston', 'Miami', 'Boston', 'Seattle', 'Sydney',
    'Melbourne', 'Auckland', 'Perth', 'Johannesburg', 'Cape Town', 'Nairobi', 'Addis Ababa', 'Accra',
    'Casablanca', 'Tunis', 'Algiers', 'Khartoum', 'Dar es Salaam', 'Kinshasa', 'Luanda', 'Lima',
    'Bogota', 'Santiago', 'Caracas', 'Quito', 'Havana', 'Panama City', 'San Jose', 'Guatemala City',
    'Santo Domingo', 'Montevideo', 'Asuncion', 'La Paz', 'Macau', 'Xiamen', 'Hangzhou', 'Nanjing',
    'Tianjin', 'Chongqing', 'Xian', 'Dalian', 'Qingdao', 'Osaka', 'Busan', 'Fukuoka',
    'Cebu', 'Surabaya', 'Medan', 'Penang', 'Chiang Mai', 'Da Nang', 'Lyon', 'Marseille',
    'Manchester', 'Birmingham', 'Glasgow', 'Dublin', 'Edinburgh', 'Porto', 'Seville', 'Valencia',
    'Naples', 'Turin', 'Krakow', 'Gdansk', 'Odessa', 'Kharkiv', 'Novosibirsk', 'Yekaterinburg',
    'Kazan',
]


@dataclass(frozen=True)
class Person:
    pid: str
    name: str
    dob: str
    city: str
    phone: str
    group: str

    def values(self) -> dict[str, str]:
        return {"name": self.name, "dob": self.dob, "city": self.city, "phone": self.phone}


class PopulationGenerator:
    """Deterministic generator; every person draws a fresh phone number (unique)."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self._phones: set[str] = set()
        self._next_id = 0
        self._groups = list(NAME_GROUPS)
        n = len(CITIES)
        self._city_weights = [1.0 / (i + 1) ** 0.9 for i in range(n)]
        self._dob_start = _dt.date(1940, 1, 1).toordinal()
        self._dob_end = _dt.date(2005, 12, 31).toordinal()

    def _name(self, group: str) -> str:
        surnames, given = NAME_GROUPS[group]
        g = self.rng.choice(given)
        s = self.rng.choice(surnames)
        if group in ("mandarin", "cantonese", "vietnamese") and self.rng.random() < 0.6:
            g = g + " " + self.rng.choice(given)
        elif group in ("hispanic", "anglo", "slavic", "south_asian", "arabic") and self.rng.random() < 0.3:
            g = g + " " + self.rng.choice(given)
        if group in ("mandarin", "cantonese", "vietnamese"):
            return f"{s} {g}"
        return f"{g} {s}"

    def _phone(self) -> str:
        while True:
            p = "".join(self.rng.choice("0123456789") for _ in range(9))
            p = self.rng.choice(["852", "86", "44", "971", "65", "1", "91", "84"]) + p
            if p not in self._phones:
                self._phones.add(p)
                return p

    def person(self) -> Person:
        group = self.rng.choice(self._groups)
        dob = _dt.date.fromordinal(self.rng.randint(self._dob_start, self._dob_end)).isoformat()
        city = self.rng.choices(CITIES, weights=self._city_weights, k=1)[0]
        pid = f"P{self._next_id:07d}"
        self._next_id += 1
        return Person(pid, self._name(group), dob, city, self._phone(), group)

    def people(self, n: int) -> list[Person]:
        return [self.person() for _ in range(n)]
