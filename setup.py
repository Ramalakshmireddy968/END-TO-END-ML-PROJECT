'''
This is the setup.py file which is used to install the package.
It contains the name of the package, version, author, author email,'''


from setuptools import setup, find_packages

'''
this function will return the list of requirements
here we are using the requirements.txt file to get the list of requirements for the package.
'''

def get_requirements(file_path):
    ''' This function will return the list of requirements'''
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.replace("\n", "") for req in requirements]
        
        '''this is done to remove the -e . from the requirements.txt file because it is not needed for installation
        me=ee -e valla eppudu manam requirements .txt run chestamo appudr setup.py kuda run avthundi so manam -e . ni remove chesukovali'''
        
        if "-e ." in requirements:
            requirements.remove("-e .")
    
    return requirements



'''

This is the setup.py file which is used to install the package. 
It contains the name of the package, version, author, author email, 
packages and install requirements.
'''

setup(
    name="END_TO_END_ML_PROJECT",
    version="0.1.0",
    author="MUNAGALA RAM",
    author_email="munagalaramalakshmireddy540@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt")
)