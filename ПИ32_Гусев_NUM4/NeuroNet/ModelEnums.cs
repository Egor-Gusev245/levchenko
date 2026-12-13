namespace ПИ32_Гусев_NUM4.NeuroNet
{
    // Тип нейрона (определяет функцию активации)
    enum NeuronType
    {
        Hidden,
        Output
    }

    // Режим работы с файлом весов
    enum MemoryMode
    {
        GET,
        SET,
        INIT
    }

    // Режим работы нейросети
    enum NetworkMode
    {
        Train,
        Test,
        Demo
    }
}
