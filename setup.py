from setuptools import find_packages, setup

package_name = "plugged_in"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    package_data={package_name: ["data/*.npz"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Yadunund",
    maintainer_email="yadunund@gmail.com",
    description="Cable insertion policy for the AI for Industry Challenge",
    license="Apache-2.0",
)
