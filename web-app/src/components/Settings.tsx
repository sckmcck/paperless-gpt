import React from 'react';
import PromptsEditor from './PromptsEditor';

const Settings: React.FC = () => {
  return (
    <main className="p-4">
      <div className="p-6 bg-gray-100 dark:bg-gray-900">
        <PromptsEditor />
      </div>
    </main>
  );
};

export default Settings;
